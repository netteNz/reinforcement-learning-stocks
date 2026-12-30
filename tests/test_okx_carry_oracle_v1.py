"""Offline pytest suite for okx_carry_oracle_v1 (zero network calls)."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest
from rich.console import Console

from experiments.okx_carry_oracle_v1.compare_oracles import (
    aligned_paired_newey_west_t,
    extract_portfolio_returns,
    mask_bn_to_hl_eligibility,
    run_comparison,
)
from experiments.okx_carry_oracle_v1.fetch_data import (
    HOLDOUT_START,
    OKX_BAR,
    _MonthlyOrderRecordCache,
    _RateLimiter,
    okx_get_json,
    parse_okx_candles,
    parse_okx_funding_csv_bytes,
    parse_okx_price_candles,
    validate_date_window,
)
from experiments.okx_carry_oracle_v1.spec import (
    N_TRIALS_TOTAL,
    get_spec,
    prepare_okx_signal_frame,
)
from src.research.runner import run_worker
from src.research.validation import enforce_holdout_vault


def _ms(iso_utc: str) -> int:
    return int(pd.Timestamp(iso_utc, tz="UTC").timestamp() * 1000)


def _zip_csv(filename: str, csv_text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(filename, csv_text)
    return buf.getvalue()


def test_parse_okx_candles_filters_unconfirmed_and_zero_qvol() -> None:
    assert OKX_BAR == "1Dutc"
    rows = [
        # Confirmed valid bar with non-midnight timestamp floored to UTC day.
        [str(_ms("2025-01-01T00:00:00.000Z")), "100", "105", "99", "102", "5", "50", "5100", "1"],
        # Unconfirmed live bar must be dropped.
        [str(_ms("2025-01-02T00:00:00.000Z")), "102", "104", "101", "103", "2", "20", "2060", "0"],
        # Zero quote volume zombie bar must be dropped.
        [str(_ms("2025-01-03T00:00:00.000Z")), "102", "102", "102", "102", "0", "0", "0", "1"],
        # Second confirmed valid bar.
        [str(_ms("2025-01-04T00:00:00.000Z")), "104", "110", "103", "108", "3", "30", "3240", "1"],
    ]
    df = parse_okx_candles(rows)
    assert df["timestamp"].tolist() == [
        pd.Timestamp("2025-01-01T00:00:00Z"),
        pd.Timestamp("2025-01-04T00:00:00Z"),
    ]
    assert df["quote_volume"].tolist() == pytest.approx([5100.0, 3240.0])

    # Mark/index parser keeps only confirm == "1" and positive close.
    p_rows = [
        [str(_ms("2025-01-01T00:00:00Z")), "100", "101", "99", "100.5", "1"],
        [str(_ms("2025-01-02T00:00:00Z")), "100", "101", "99", "101.0", "0"],
        [str(_ms("2025-01-03T00:00:00Z")), "0", "0", "0", "0", "1"],
    ]
    pdf = parse_okx_price_candles(p_rows, "mark_close")
    assert pdf["timestamp"].tolist() == [pd.Timestamp("2025-01-01T00:00:00Z")]
    assert pdf["mark_close"].tolist() == pytest.approx([100.5])


def test_parse_okx_funding_csv_causal_boundaries_headers_and_missing_nan() -> None:
    # Mix camelCase + realizedRate preference + +4ms jitter + second instrument to filter out.
    csv_camel = "\n".join(
        [
            "instId,fundingRate,realizedRate,fundingTime",
            f"BTC-USDT-SWAP,0.9999,0.0010,{_ms('2025-01-02T00:00:00.004Z')}",
            f"BTC-USDT-SWAP,0.0002,,{_ms('2025-01-02T08:00:00.007Z')}",
            f"BTC-USDT-SWAP,0.9999,0.0003,{_ms('2025-01-02T16:00:00.002Z')}",
            # D+2 00:00:00.004Z rounds to 2025-01-03 00:00 -> belongs to fwd(2025-01-01) and causal(2025-01-03).
            "BTC-USDT-SWAP,0.9999,0.0004,2025-01-03T00:00:00.004Z",
            # Different instrument must be excluded when inst_id is supplied.
            f"ETH-USDT-SWAP,0.5000,0.5000,{_ms('2025-01-02T08:00:00Z')}",
        ]
    )
    out = parse_okx_funding_csv_bytes(
        _zip_csv("funding.csv", csv_camel),
        inst_id="BTC-USDT-SWAP",
    ).set_index("timestamp")

    d_prev = pd.Timestamp("2024-12-31T00:00:00Z")
    d0 = pd.Timestamp("2025-01-01T00:00:00Z")
    d1 = pd.Timestamp("2025-01-02T00:00:00Z")
    d2 = pd.Timestamp("2025-01-03T00:00:00Z")

    # D+1 00:00 maps to fwd(D-1), NOT fwd(D).
    assert out.loc[d_prev, "fwd_funding_1d"] == pytest.approx(0.0010, abs=1e-12)
    assert pd.isna(out.loc[d_prev, "funding_1d"])
    assert pd.isna(out.loc[d0, "funding_1d"])
    assert out.loc[d0, "fwd_funding_1d"] == pytest.approx(0.0002 + 0.0003 + 0.0004, abs=1e-12)
    assert out.loc[d1, "funding_1d"] == pytest.approx(0.0010 + 0.0002 + 0.0003, abs=1e-12)
    assert pd.isna(out.loc[d1, "fwd_funding_1d"])
    assert out.loc[d2, "funding_1d"] == pytest.approx(0.0004, abs=1e-12)

    # snake_case headers and epoch seconds (not ms) also parse cleanly.
    s_ts = int(pd.Timestamp("2025-02-01T08:00:00Z").timestamp())
    csv_snake = f"instrument_name,funding_rate,realized_rate,funding_time\nBTC-USDT-SWAP,0.001,0.0005,{s_ts}\n"
    out_snake = parse_okx_funding_csv_bytes(csv_snake.encode("utf-8"), inst_id="BTC-USDT-SWAP").set_index("timestamp")
    assert out_snake.loc[pd.Timestamp("2025-02-01T00:00:00Z"), "funding_1d"] == pytest.approx(0.0005, abs=1e-12)
    assert out_snake.loc[pd.Timestamp("2025-01-31T00:00:00Z"), "fwd_funding_1d"] == pytest.approx(0.0005, abs=1e-12)


def test_okx_get_json_handles_50011_retry_51001_skip_and_unknown_error() -> None:
    calls = {"n": 0}

    def handler_retry(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(200, json={"code": "50011", "msg": "Requests too frequent", "data": []})
        return httpx.Response(200, json={"code": "0", "msg": "", "data": [["ok"]]})

    limiter = _RateLimiter(rps=1000.0)
    with httpx.Client(transport=httpx.MockTransport(handler_retry)) as client:
        payload = okx_get_json(client, "https://www.okx.com/test", limiter=limiter, base_delay_s=0.001)
    assert calls["n"] == 2
    assert payload is not None and payload["data"] == [["ok"]]

    def handler_unlisted(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"code": "51001", "msg": "Instrument ID does not exist", "data": []})

    with httpx.Client(transport=httpx.MockTransport(handler_unlisted)) as client:
        assert okx_get_json(client, "https://www.okx.com/test", limiter=limiter, base_delay_s=0.001) is None

    def handler_unknown(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"code": "50001", "msg": "Service unavailable", "data": []})

    with httpx.Client(transport=httpx.MockTransport(handler_unknown)) as client:
        with pytest.raises(RuntimeError, match="50001"):
            okx_get_json(client, "https://www.okx.com/test", limiter=limiter, base_delay_s=0.001)


def test_holdout_download_guard_and_vault_purge() -> None:
    assert HOLDOUT_START == "2025-11-01"
    s, e = validate_date_window("2023-03-01", "2025-10-31")
    assert s == pd.Timestamp("2023-03-01T00:00:00Z")
    assert e == pd.Timestamp("2025-10-31T00:00:00Z")

    with pytest.raises(ValueError, match="2025-11-01"):
        validate_date_window("2023-03-01", "2025-11-01")
    with pytest.raises(ValueError, match="2025-11-01"):
        validate_date_window("2023-03-01", "2025-12-31")

    # Explicit override permits holdout window.
    _, e_allowed = validate_date_window("2023-03-01", "2025-11-15", allow_holdout_download=True)
    assert e_allowed == pd.Timestamp("2025-11-15T00:00:00Z")

    # prepare_okx_signal_frame rejects holdout rows unless allow_holdout=True.
    bad_okx = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2025-10-31", "2025-11-01"], utc=True),
            "symbol": ["BTC-USD", "BTC-USD"],
            "quote_volume": [1e7, 1e7],
            "funding_1d": [0.0001, 0.0001],
            "basis_close": [0.0001, 0.0001],
        }
    )
    with pytest.raises(ValueError, match="Holdout vault violation"):
        prepare_okx_signal_frame(bad_okx)

    # Trailing dev bar 2025-10-31 is purged when label_horizon_bars=1.
    full = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-10-29", "2025-11-02", tz="UTC"),
            "symbol": "BTC-USD",
            "fwd_return": 0.01,
            "realized_return": 0.01,
            "fwd_funding_1d": 0.0002,
        }
    )
    dev, hold = enforce_holdout_vault(full, HOLDOUT_START, unlock_holdout=False, label_horizon_bars=1)
    assert hold.empty
    assert dev["timestamp"].max() == pd.Timestamp("2025-10-31T00:00:00Z")
    assert dev.loc[dev["timestamp"] == pd.Timestamp("2025-10-31T00:00:00Z"), ["fwd_return", "realized_return", "fwd_funding_1d"]].isna().all().all()
    assert dev.loc[dev["timestamp"] == pd.Timestamp("2025-10-30T00:00:00Z"), "fwd_return"].iloc[0] == pytest.approx(0.01)


def test_execution_date_alignment_cancels_shared_market_shocks() -> None:
    rng = np.random.default_rng(42)
    n = 120
    exec_dates = pd.date_range("2025-01-01", periods=n, freq="D", tz="UTC")
    # Large common market shock dominates raw returns; OKX adds a steady +15 bp/day alpha edge.
    market_shock = rng.normal(0.0, 0.05, size=n)
    alpha = 0.0015 + rng.normal(0.0, 0.0004, size=n)

    # Duplicate rows per timestamp mimic long_short_bucket_metrics weights_df output.
    w_okx = pd.DataFrame(
        {
            "timestamp": np.repeat(exec_dates, 2),
            "symbol": ["BTC-USD", "ETH-USD"] * n,
            "port_net_ret": np.repeat(market_shock + alpha, 2),
        }
    )
    # Delayed 1d series records exec_date = t's return on signal timestamp = t - 1 day.
    w_bn_d1 = pd.DataFrame(
        {
            "timestamp": np.repeat(exec_dates - pd.Timedelta(days=1), 2),
            "symbol": ["BTC-USD", "ETH-USD"] * n,
            "port_net_ret": np.repeat(market_shock, 2),
        }
    )

    r_okx_exec = extract_portfolio_returns(w_okx, delay_days=0)
    r_bn_exec = extract_portfolio_returns(w_bn_d1, delay_days=1)
    r_bn_misaligned = extract_portfolio_returns(w_bn_d1, delay_days=0)

    assert len(r_okx_exec) == n
    assert len(r_bn_exec) == n

    t_aligned, n_aligned = aligned_paired_newey_west_t(r_okx_exec, r_bn_exec, lags=21)
    t_misaligned, _ = aligned_paired_newey_west_t(r_okx_exec, r_bn_misaligned, lags=21)

    assert n_aligned == n
    assert t_aligned > 20.0
    assert abs(t_misaligned) < 2.0


def test_spec_smoke_and_compare_oracles_cp1252_artifacts(tmp_path: Path) -> None:
    spec = get_spec()
    assert N_TRIALS_TOTAL == 38
    real_cfgs = spec.default_configs(smoke=False)
    assert len(real_cfgs) == 2
    assert [c.params["name"] for c in real_cfgs] == [
        "okx_carry_b30_t3_vt15",
        "okx_carry_basis_b30_t3_vt15",
    ]
    assert all(c.holdout_start == HOLDOUT_START and c.label_horizon_bars == 1 for c in real_cfgs)

    shard_path = run_worker(spec, tmp_path / "run", smoke=True, unlock_holdout=False)
    shard_df = pd.read_csv(shard_path)
    assert len(shard_df) == 1
    assert shard_df.loc[0, "exp_id"] == "okx_carry_oracle_v1"
    assert shard_df.loc[0, "beta_col"] == "btc_beta_30d"
    assert shard_df.loc[0, "beta_hedge_symbol"] == "BTC-USD"
    assert not bool(shard_df.loc[0, "holdout_unlocked"])
    assert np.isfinite(float(shard_df.loc[0, "net_sharpe"]))

    # Render compare_oracles through a strict cp1252 stream to guarantee no UnicodeEncodeError.
    raw_buf = io.BytesIO()
    cp1252_stream = io.TextIOWrapper(raw_buf, encoding="cp1252", errors="strict")
    cp1252_console = Console(file=cp1252_stream, width=120, force_terminal=False, color_system=None)

    out_dir = tmp_path / "compare"
    comp_df, yearly_df, gates_df = run_comparison(smoke=True, out_dir=out_dir, console=cp1252_console)
    cp1252_stream.flush()
    rendered = raw_buf.getvalue().decode("cp1252")
    assert "okx_carry_oracle_v1" in rendered
    assert "DSR(38)" in rendered

    for fname in ("oracle_comparison.csv", "yearly_breakdown.csv", "gates.csv"):
        assert (out_dir / fname).exists()

    assert set(comp_df["universe"].unique()) == {"matched", "operational"}
    assert set(comp_df["cost"].unique()) == {"10bp", "19bp"}
    assert set(yearly_df["year"].unique()) == {2023, 2024, 2025}
    assert set(gates_df["variant"].unique()) == {"carry", "carry_basis"}
    assert {"gate1_delay_recovery", "gate2_drawdown_tail_fix", "gate3_signal_stability", "all_gates_pass"}.issubset(
        gates_df.columns
    )
    # Smoke synthetic run starts in 2025, so missing 2023/2024 are flagged honestly in notes.
    assert gates_df["note"].str.contains("2023").all()


def test_okx_fetch_uses_market_history_endpoints() -> None:
    fetch_path = Path(__file__).resolve().parents[1] / "experiments" / "okx_carry_oracle_v1" / "fetch_data.py"
    fetch_src = fetch_path.read_text(encoding="utf-8")
    assert "/api/v5/market/history-candles" in fetch_src
    assert "/api/v5/market/history-mark-price-candles" in fetch_src
    assert "/api/v5/market/history-index-candles" in fetch_src
    assert "/api/v5/public/history-candles" not in fetch_src
    assert "/api/v5/public/history-mark-price-candles" not in fetch_src
    assert "/api/v5/public/history-index-candles" not in fetch_src


def test_operational_binance_respects_hl_eligibility() -> None:
    dates = pd.date_range("2025-01-01", periods=35, freq="D", tz="UTC")
    # LIQUID-USD clears HL's 30-bar & $1M 30d ADV rule; THIN-USD is liquid on BN only.
    hl_rows = []
    bn_rows = []
    for dt in dates:
        hl_rows.append({"timestamp": dt, "symbol": "LIQUID-USD", "quote_volume": 2_000_000.0})
        hl_rows.append({"timestamp": dt, "symbol": "THIN-USD", "quote_volume": 200_000.0})
        bn_rows.append({"timestamp": dt, "symbol": "LIQUID-USD", "carry": 0.5, "carry_basis": 0.4, "carry_taker": 0.6})
        bn_rows.append({"timestamp": dt, "symbol": "THIN-USD", "carry": -0.5, "carry_basis": -0.4, "carry_taker": -0.6})

    op_bn = mask_bn_to_hl_eligibility(pd.DataFrame(hl_rows), pd.DataFrame(bn_rows))
    # All rows remain in the frame so held rolling-off tranches keep earning returns.
    assert len(op_bn) == len(hl_rows)
    liquid = op_bn.loc[op_bn["symbol"] == "LIQUID-USD"].sort_values("timestamp")
    thin = op_bn.loc[op_bn["symbol"] == "THIN-USD"].sort_values("timestamp")

    # Bars 1..29 fail >= 30 prior bars even for LIQUID-USD.
    assert liquid.iloc[:29][["carry", "carry_basis", "carry_taker"]].isna().all().all()
    assert liquid.iloc[29:]["carry_taker"].eq(0.6).all()
    # THIN-USD stays masked across every bar including >= 30.
    assert thin[["carry", "carry_basis", "carry_taker"]].isna().all().all()


def test_mask_bn_to_hl_eligibility_handles_unsorted_duplicate_index() -> None:
    dates = pd.date_range("2025-01-01", periods=32, freq="D", tz="UTC")
    hl_df = pd.DataFrame(
        {"timestamp": dates, "symbol": "BTC-USD", "quote_volume": 2_000_000.0},
        index=[0] * len(dates),
    ).iloc[::-1]
    bn_df = pd.DataFrame(
        {"timestamp": dates, "symbol": "BTC-USD", "carry": 0.25, "carry_basis": 0.25, "carry_taker": 0.25}
    )
    out = mask_bn_to_hl_eligibility(hl_df, bn_df).sort_values("timestamp")
    assert out.iloc[:29]["carry_taker"].isna().all()
    assert out.iloc[29:]["carry_taker"].eq(0.25).all()


def test_okx_get_json_handles_non_json_and_non_dict() -> None:
    limiter = _RateLimiter(rps=1000.0)

    def handler_html(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>waf</html>")

    with httpx.Client(transport=httpx.MockTransport(handler_html)) as client:
        with pytest.raises(RuntimeError, match="invalid JSON"):
            okx_get_json(client, "https://www.okx.com/test", limiter=limiter, max_retries=1, base_delay_s=0.001)

    def handler_list(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=["not", "a", "dict"])

    with httpx.Client(transport=httpx.MockTransport(handler_list)) as client:
        with pytest.raises(RuntimeError, match="unexpected JSON payload type"):
            okx_get_json(client, "https://www.okx.com/test", limiter=limiter, max_retries=0, base_delay_s=0.001)


def test_order_record_cache_does_not_cache_transient_failure() -> None:
    cache = _MonthlyOrderRecordCache()
    limiter = _RateLimiter(rps=1000.0)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, text="busy")
        if "orderRecord" in str(request.url):
            return httpx.Response(200, json={"code": "0", "data": [{"url": "https://static.okx.com/ok.zip"}]})
        return httpx.Response(200, content=_zip_csv("f.csv", "instId,fundingRate,fundingTime\nBTC-USDT-SWAP,0.0001,1704067200000\n"))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        blobs = cache.get_month_blobs(client, "202401", limiter=limiter)
    assert len(blobs) == 1
    assert calls["n"] == 3


def test_fetch_data_drops_holdout_settlements_on_boundary_day() -> None:
    from experiments.okx_carry_oracle_v1.fetch_data import fetch_symbol

    t_in = _ms("2025-10-31T16:00:00Z")
    t_holdout = _ms("2025-11-01T08:00:00Z")
    funding_csv = (
        "instId,realizedRate,fundingTime\n"
        f"BTC-USDT-SWAP,0.0002,{t_in}\n"
        f"BTC-USDT-SWAP,0.0009,{t_holdout}\n"
    )
    zip_bytes = _zip_csv("btc.csv", funding_csv)

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "history-candles" in url:
            return httpx.Response(200, json={"code": "0", "data": [[str(_ms("2025-10-31T00:00:00Z")), "100", "101", "99", "100", "1", "10", "1000", "1"]]})
        if "history-mark-price-candles" in url or "history-index-candles" in url:
            return httpx.Response(200, json={"code": "0", "data": [[str(_ms("2025-10-31T00:00:00Z")), "100", "101", "99", "100", "1"]]})
        if "market-data-history" in url:
            return httpx.Response(200, json={"code": "0", "data": [{"url": "https://static.okx.com/btc.zip"}]})
        if "btc.zip" in url:
            return httpx.Response(200, content=zip_bytes)
        return httpx.Response(200, json={"code": "0", "data": []})

    orig_client = httpx.Client

    class _MockedClient(orig_client):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["transport"] = httpx.MockTransport(handler)
            super().__init__(*args, **kwargs)

    import experiments.okx_carry_oracle_v1.fetch_data as fd
    prev = fd.httpx.Client
    fd.httpx.Client = _MockedClient  # type: ignore[assignment]
    try:
        frame, _ = fetch_symbol(
            "BTCUSDT",
            pd.Timestamp("2025-10-31", tz="UTC"),
            pd.Timestamp("2025-10-31", tz="UTC"),
            limiter=_RateLimiter(rps=1000.0),
            order_record_cache=_MonthlyOrderRecordCache(),
            allow_holdout_download=False,
        )
    finally:
        fd.httpx.Client = prev  # type: ignore[assignment]

    assert frame.loc[0, "funding_1d"] == pytest.approx(0.0002)
    assert pd.isna(frame.loc[0, "fwd_funding_1d"])
