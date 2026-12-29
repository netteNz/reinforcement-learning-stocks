"""Tests for scripts/live_carry_snapshot.py (funding reconstruction & offline oracle export)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.crypto_carry_v1.spec import _build_synthetic_panel
from scripts.live_carry_snapshot import (
    LIVE_EXP_ID,
    PAPER_RULE_VERSION,
    _append_paper_log,
    _load_cross_venue_metrics,
    compute_hl_eligibility,
    generate_live_snapshot,
    parse_hyperliquid_meta_and_ctxs,
    reconstruct_funding_1d_from_1h_premium,
)


def _reject_json_constant(token: str) -> None:
    raise AssertionError(f"Invalid JSON constant emitted: {token}")


def _make_hl_candles(panel: pd.DataFrame, quote_volume: float = 5_000_000.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(panel["timestamp"], utc=True),
            "symbol": panel["symbol"].astype(str),
            "raw_symbol": panel["symbol"].astype(str).str.replace("-USD", "", regex=False),
            "close": panel["close"].astype(float),
            "volume": quote_volume / panel["close"].astype(float),
            "quote_volume": float(quote_volume),
        }
    )


def _make_hl_active(panel: pd.DataFrame, exclude: set[str] | None = None, day_vlm: float = 10_000_000.0) -> dict[str, dict[str, object]]:
    excl = exclude or set()
    return {
        sym: {
            "hl_coin": sym.replace("-USD", ""),
            "hl_mark_px": 123.45,
            "hl_oracle_px": 123.40,
            "hl_funding_1h": 0.0000125,
            "hl_day_ntl_vlm": float(day_vlm),
        }
        for sym in sorted(panel["symbol"].unique())
        if sym not in excl
    }


def test_reconstruct_funding_1d_from_1h_premium_twap_and_boundary() -> None:
    # Two full UTC days plus 16:00..23:00Z prior day so 00:00Z settlement on day 1 is complete.
    hours = pd.date_range("2026-12-20 16:00", periods=56, freq="1h", tz="UTC")
    # Constant mid-premium: 0.0002 -> interest clamp gives 0.0002 + (0.0001 - 0.0002) = 0.0001 (1 bp/8h).
    prem = pd.DataFrame({"timestamp": hours, "mid_premium": 0.0002})
    out = reconstruct_funding_1d_from_1h_premium(prem)

    d1 = pd.Timestamp("2026-12-21T00:00:00Z")
    d2 = pd.Timestamp("2026-12-22T00:00:00Z")
    by_ts = out.set_index("timestamp")
    # Three 8h settlements (00:00, 08:00, 16:00) on day 1 = 3 * 0.0001 = 0.0003.
    assert by_ts.loc[d1, "funding_1d"] == pytest.approx(0.0003, abs=1e-12)
    # fwd_funding_1d(D1) covers (D2 00:00, D3 00:00] -> D2 08:00, 16:00, and D3 00:00 = 3 * 0.0001.
    assert by_ts.loc[d1, "fwd_funding_1d"] == pytest.approx(0.0003, abs=1e-12)
    assert by_ts.loc[d2, "funding_1d"] == pytest.approx(0.0003, abs=1e-12)


def test_parse_hyperliquid_meta_and_ctxs_filters_delisted() -> None:
    payload = [
        {
            "universe": [
                {"name": "BTC", "isDelisted": False},
                {"name": "SOL", "isDelisted": False},
                {"name": "OLD", "isDelisted": True},
                {"name": "ZERO", "isDelisted": False},
            ]
        },
        [
            {"markPx": "90000.5", "oraclePx": "90000.0", "funding": "0.0000125", "dayNtlVlm": "500000000", "openInterest": "1000"},
            {"markPx": "180.25", "oraclePx": "180.2", "funding": "-0.00001", "dayNtlVlm": "200000000", "openInterest": "50000"},
            {"markPx": "1.0", "oraclePx": "1.0", "funding": "0.0", "dayNtlVlm": "100", "openInterest": "1"},
            {"markPx": "0.0", "oraclePx": "0.0", "funding": "0.0", "dayNtlVlm": "0", "openInterest": "0"},
        ],
    ]
    active = parse_hyperliquid_meta_and_ctxs(payload)
    assert set(active.keys()) == {"BTC-USD", "SOL-USD"}
    assert active["BTC-USD"]["hl_mark_px"] == pytest.approx(90000.5)
    assert active["SOL-USD"]["hl_funding_1h"] == pytest.approx(-0.00001)


def test_generate_live_snapshot_offline_end_to_end(tmp_path: Path) -> None:
    panel = _build_synthetic_panel(n_days=90)
    hl_candles = _make_hl_candles(panel, quote_volume=5_000_000.0)
    out_dir = tmp_path / "dashboard_signals"
    out_dir.mkdir(parents=True)
    paper_log = tmp_path / "paper_logs" / "hyperliquid_carry_v1.jsonl"

    # Seed stale delisted crypto file, old rankings file, and unrelated stock file.
    (out_dir / "luna-usd_signals.json").write_text("{}", encoding="utf-8")
    (out_dir / "rankings_crypto_carry_v2.json").write_text("{}", encoding="utf-8")
    (out_dir / "nvda_signals.json").write_text('{"symbol":"NVDA"}', encoding="utf-8")

    # Active HL subset excludes a few coins to verify filtering & stale cleanup.
    hl_active = _make_hl_active(panel, exclude={"NEAR-USD"})

    summary = generate_live_snapshot(
        panel_df=panel,
        hl_active=hl_active,
        hl_candles_df=hl_candles,
        out_dir=out_dir,
        paper_log_path=paper_log,
        export_bars=30,
        clean_stale=True,
        now_utc=pd.Timestamp("2025-12-31T12:00:00Z"),
    )

    # Stale crypto & old rankings removed; stock file preserved.
    assert not (out_dir / "luna-usd_signals.json").exists()
    assert not (out_dir / "rankings_crypto_carry_v2.json").exists()
    assert (out_dir / "nvda_signals.json").exists()
    assert not (out_dir / "near-usd_signals.json").exists()

    latest_path = out_dir / "rankings_latest.json"
    exp_path = out_dir / f"rankings_{LIVE_EXP_ID}.json"
    assert latest_path.exists() and exp_path.exists()

    rankings = json.loads(latest_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    assert rankings["schema_version"] == 2
    assert rankings["exp_id"] == LIVE_EXP_ID
    assert rankings["venue"] == "hyperliquid"
    assert rankings["rule_version"] == PAPER_RULE_VERSION
    assert rankings["eligibility_verified"] is True
    assert rankings["production_ready"] is False
    assert rankings["gross_leverage"] > 0.0
    assert any(r["action"] == 1 for r in rankings["rankings"])
    assert any(r["action"] == -1 for r in rankings["rankings"])
    assert rankings["research_metrics"]["net_sharpe"] == pytest.approx(1.285, abs=1e-3)
    assert rankings["research_metrics"]["net_sharpe_19bp"] == pytest.approx(1.030, abs=1e-3)
    assert rankings["research_metrics"]["mean_ic"] is None
    assert rankings["research_metrics"]["ic_ir"] is None
    assert rankings["research_metrics"]["dsr"] is None
    assert rankings["research_metrics"]["btc_beta"] is None

    # A rerun on the same (as_of_utc, trial_name, rule_version) must leave the log untouched.
    assert paper_log.exists()
    assert summary["paper_logged"] is True
    first_bytes = paper_log.read_bytes()
    lines_first = [ln for ln in paper_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines_first) == 1

    rerun = generate_live_snapshot(
        panel_df=panel,
        hl_active=hl_active,
        hl_candles_df=hl_candles,
        out_dir=out_dir,
        paper_log_path=paper_log,
        export_bars=30,
        clean_stale=True,
        now_utc=pd.Timestamp("2025-12-31T12:00:00Z"),
        prices_at_utc="2025-12-31T12:00:00Z",
    )
    assert rerun["paper_logged"] is False
    assert paper_log.read_bytes() == first_bytes
    assert summary["n_tradable_coins"] == len(hl_active)

    btc_sig = json.loads((out_dir / "btc-usd_signals.json").read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    assert btc_sig["schema_version"] == 2
    assert btc_sig["production_ready"] is False
    assert len(btc_sig["signals"]) == 30


def test_hl_30d_eligibility_excludes_new_keeps_tranche_rolloff_and_warns_24h(tmp_path: Path) -> None:
    panel = _build_synthetic_panel(n_days=90)
    last_ts = pd.to_datetime(panel["timestamp"], utc=True).max()
    now_utc = last_ts + pd.Timedelta(days=1, hours=12)

    # First run with all symbols eligible to find an active non-hedge leg on day t-1.
    full_candles = _make_hl_candles(panel, quote_volume=5_000_000.0)
    hl_active = _make_hl_active(panel, day_vlm=5_000_000.0)
    prev_ts = last_ts - pd.Timedelta(days=1)
    probe = generate_live_snapshot(
        panel_df=panel,
        hl_active=hl_active,
        hl_candles_df=full_candles,
        out_dir=tmp_path / "probe",
        paper_log_path=tmp_path / "probe.jsonl",
        as_of=prev_ts.strftime("%Y-%m-%d"),
        now_utc=now_utc,
    )
    rolloff_sym = next(r["symbol"] for r in probe["rankings"] if r["action"] != 0 and r["side"] != "HEDGE")
    never_elig_sym = next(
        s for s in sorted(panel["symbol"].unique()) if s not in (rolloff_sym, "BTC-USD")
    )
    warn_24h_sym = next(
        s for s in sorted(panel["symbol"].unique()) if s not in (rolloff_sym, never_elig_sym, "BTC-USD")
    )

    candles = full_candles.copy()
    # Always illiquid on 30d ADV even though live 24h volume is $5M.
    candles.loc[candles["symbol"] == never_elig_sym, "quote_volume"] = 200_000.0
    # Drop rolloff_sym 30d ADV below $1M on the final day only (still held in day t-1's 3-day tranche).
    # Prior 29 days at $1.01M + final day at $0.1M pushes the 30d mean to $0.98M (< $1M).
    mask_roll = candles["symbol"] == rolloff_sym
    candles.loc[mask_roll & (candles["timestamp"] < last_ts), "quote_volume"] = 1_010_000.0
    candles.loc[mask_roll & (candles["timestamp"] == last_ts), "quote_volume"] = 100_000.0

    # Set live 24h volume < $1M ONLY on warn_24h_sym (its 30d ADV stays $5M, so it must stay eligible).
    hl_active[warn_24h_sym]["hl_day_ntl_vlm"] = 500_000.0
    hl_active[never_elig_sym]["hl_day_ntl_vlm"] = 5_000_000.0

    out_dir = tmp_path / "signals"
    paper_log = tmp_path / "paper.jsonl"
    summary = generate_live_snapshot(
        panel_df=panel,
        hl_active=hl_active,
        hl_candles_df=candles,
        out_dir=out_dir,
        paper_log_path=paper_log,
        export_bars=10,
        now_utc=now_utc,
    )

    by_sym = {r["symbol"]: r for r in summary["rankings"]}
    # Never-eligible symbol excluded even though 24h volume is $5M.
    assert never_elig_sym not in by_sym
    assert not (out_dir / f"{never_elig_sym.lower()}_signals.json").exists()

    # warn_24h_sym passes 30d rule and only carries a warning.
    assert warn_24h_sym in by_sym
    assert by_sym[warn_24h_sym]["hl_eligible"] is True
    assert by_sym[warn_24h_sym]["low_24h_vol_warning"] is True

    # rolloff_sym remains held from day t-1's tranche, labeled as rolloff with null score/rank.
    assert rolloff_sym in by_sym
    roll = by_sym[rolloff_sym]
    assert roll["hl_eligible"] is False
    assert roll["tranche_rolloff"] is True
    assert roll["action"] != 0
    assert roll["score"] is None
    assert roll["rank_pct"] is None

    roll_sig_path = out_dir / f"{rolloff_sym.lower()}_signals.json"
    roll_sig = json.loads(roll_sig_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    last_bar = roll_sig["signals"][-1]
    assert last_bar["reason"] == "tranche_rolloff_ineligible"
    assert last_bar["signal_score"] is None
    assert last_bar["rank_pct"] is None
    assert last_bar["confidence"] is None


def test_generate_live_snapshot_requires_hl_candles_unless_bypassed(tmp_path: Path) -> None:
    panel = _build_synthetic_panel(n_days=90)
    hl_active = _make_hl_active(panel)
    with pytest.raises(ValueError, match="Hyperliquid daily candles are required"):
        generate_live_snapshot(
            panel_df=panel,
            hl_active=hl_active,
            hl_candles_df=None,
            out_dir=tmp_path / "sig",
            paper_log_path=tmp_path / "paper.jsonl",
        )

    summary = generate_live_snapshot(
        panel_df=panel,
        hl_active=hl_active,
        hl_candles_df=None,
        allow_unverified_offline=True,
        out_dir=tmp_path / "sig",
        paper_log_path=tmp_path / "paper.jsonl",
    )
    assert summary["eligibility_verified"] is False


def test_partial_utc_day_dropped_from_hl_eligibility() -> None:
    days = pd.date_range("2026-11-28", periods=31, freq="D", tz="UTC")
    df = pd.DataFrame(
        {
            "timestamp": days,
            "symbol": "BTC-USD",
            "raw_symbol": "BTC",
            "close": 50000.0,
            "volume": 100.0,
            "quote_volume": [2_000_000.0] * 30 + [100_000.0],  # day 31 (today) is partial
        }
    )
    elig = compute_hl_eligibility(df, now_utc=pd.Timestamp("2026-12-28T14:00:00Z"))
    assert elig["timestamp"].max() == pd.Timestamp("2026-12-27T00:00:00Z")
    assert elig.iloc[-1]["hl_qvol_30d"] == pytest.approx(2_000_000.0)
    assert bool(elig.iloc[-1]["hl_eligible"]) is True


def test_cross_venue_metrics_match_trial_name_only() -> None:
    from experiments.crypto_carry_v3.spec import CryptoCarryV3Spec

    spec = CryptoCarryV3Spec()
    cfg_primary = next(c for c in spec.default_configs() if c.params["name"] == "b30_hedged_t3_vt15")
    cfg_other = next(c for c in spec.default_configs() if c.params["name"] == "v2_unhedged_t3_vt15")
    assert cfg_primary.params["variant"] == cfg_other.params["variant"] == "carry_taker"

    m_primary = _load_cross_venue_metrics("b30_hedged_t3_vt15", cfg_primary, eligibility_verified=True)
    assert m_primary["net_sharpe"] == pytest.approx(1.285, abs=1e-3)
    assert m_primary["net_sharpe_19bp"] == pytest.approx(1.030, abs=1e-3)
    assert m_primary["mean_ic"] is None
    assert m_primary["ic_ir"] is None
    assert m_primary["dsr"] is None
    assert m_primary["btc_beta"] is None

    m_other = _load_cross_venue_metrics("v2_unhedged_t3_vt15", cfg_other, eligibility_verified=True)
    for k in ("mean_ic", "ic_ir", "gross_sharpe", "net_sharpe", "net_sharpe_19bp", "max_drawdown", "cum_return_net", "avg_turnover", "btc_beta", "dsr", "n_periods"):
        assert m_other[k] is None


def test_paper_log_preserves_legacy_v1_entry_byte_identical(tmp_path: Path) -> None:
    panel = _build_synthetic_panel(n_days=90)
    last_ts = pd.to_datetime(panel["timestamp"], utc=True).max()
    as_of_str = last_ts.strftime("%Y-%m-%d")
    as_of_utc = last_ts.strftime("%Y-%m-%dT%H:%M:%SZ")
    hl_candles = _make_hl_candles(panel, quote_volume=5_000_000.0)
    hl_active = _make_hl_active(panel)

    paper_log = tmp_path / "hyperliquid_carry_v1.jsonl"
    legacy_line = (
        f'{{"as_of_utc": "{as_of_utc}", "trial_name": "b30_hedged_t3_vt15", '
        f'"gross_leverage": 1.267222, "positions": []}}'
    )
    legacy_bytes = legacy_line.encode("utf-8")
    paper_log.write_bytes(legacy_bytes + b"\n")

    now_utc = last_ts + pd.Timedelta(days=1, hours=12)
    generate_live_snapshot(
        panel_df=panel,
        hl_active=hl_active,
        hl_candles_df=hl_candles,
        out_dir=tmp_path / "sig",
        paper_log_path=paper_log,
        as_of=as_of_str,
        now_utc=now_utc,
    )
    raw_lines = paper_log.read_bytes().splitlines()
    assert len(raw_lines) == 2
    assert raw_lines[0] == legacy_bytes
    v2_obj = json.loads(raw_lines[1].decode("utf-8"), parse_constant=_reject_json_constant)
    assert v2_obj["rule_version"] == PAPER_RULE_VERSION
    assert v2_obj["as_of_utc"] == as_of_utc

    # Re-running v2 for the same date leaves the whole file byte-identical.
    bytes_after_first = paper_log.read_bytes()
    generate_live_snapshot(
        panel_df=panel,
        hl_active=hl_active,
        hl_candles_df=hl_candles,
        out_dir=tmp_path / "sig",
        paper_log_path=paper_log,
        as_of=as_of_str,
        now_utc=now_utc,
    )
    assert paper_log.read_bytes() == bytes_after_first


@pytest.mark.parametrize("ending", [b"\r\n", b""])
def test_paper_log_append_keeps_existing_bytes_and_first_write_wins(tmp_path: Path, ending: bytes) -> None:
    log = tmp_path / "paper.jsonl"
    legacy = b'{"as_of_utc": "2026-12-26T00:00:00Z", "trial_name": "t", "positions": []}' + ending
    log.write_bytes(legacy)
    entry = {"as_of_utc": "2026-12-26T00:00:00Z", "trial_name": "t", "rule_version": PAPER_RULE_VERSION, "n": 1}

    assert _append_paper_log(log, entry) is True
    after = log.read_bytes()
    assert after.startswith(legacy)
    assert after.count(b"\n") == 2
    assert [json.loads(ln) for ln in after.splitlines()][1]["n"] == 1

    assert _append_paper_log(log, {**entry, "n": 2}) is False
    assert log.read_bytes() == after


def test_paper_log_corrupt_line_raises_without_writing(tmp_path: Path) -> None:
    log = tmp_path / "paper.jsonl"
    log.write_bytes(b'{"as_of_utc": "x"}\n{"truncat')
    with pytest.raises(ValueError, match="line 2"):
        _append_paper_log(log, {"as_of_utc": "y", "trial_name": "t", "rule_version": "r"})
    assert log.read_bytes() == b'{"as_of_utc": "x"}\n{"truncat'


def test_paper_log_records_price_time_and_unrounded_marks(tmp_path: Path) -> None:
    panel = _build_synthetic_panel(n_days=90)
    last_ts = pd.to_datetime(panel["timestamp"], utc=True).max()
    hl_active = _make_hl_active(panel)
    hl_active["SOL-USD"]["hl_mark_px"] = 0.000012345678912
    hl_active["SOL-USD"]["hl_coin"] = "kSOL"
    hl_active["NOTINPANEL-USD"] = {"hl_coin": "NOTINPANEL", "hl_mark_px": 1.0}
    kwargs: dict[str, object] = {
        "panel_df": panel,
        "hl_active": hl_active,
        "hl_candles_df": _make_hl_candles(panel),
        "out_dir": tmp_path / "sig",
        "now_utc": last_ts + pd.Timedelta(days=1, hours=12),
    }
    generate_live_snapshot(**kwargs, paper_log_path=tmp_path / "a.jsonl", prices_at_utc="2026-01-02T12:34:56Z")
    entry = json.loads((tmp_path / "a.jsonl").read_text(encoding="utf-8"))
    assert entry["prices_at_utc"] == "2026-01-02T12:34:56Z"
    assert set(entry["hl_marks"]) == set(panel["symbol"].unique())
    assert entry["hl_marks"]["SOL-USD"] == {"hl_coin": "kSOL", "mark_px": 0.000012345678912}

    generate_live_snapshot(**kwargs, paper_log_path=tmp_path / "b.jsonl")
    assert json.loads((tmp_path / "b.jsonl").read_text(encoding="utf-8"))["prices_at_utc"] is None


def test_missing_btc_closed_candle_fails_closed_without_writing(tmp_path: Path) -> None:
    panel = _build_synthetic_panel(n_days=90)
    last_ts = pd.to_datetime(panel["timestamp"], utc=True).max()
    now_utc = last_ts + pd.Timedelta(days=1, hours=12)
    candles = _make_hl_candles(panel, quote_volume=5_000_000.0)
    candles = candles.loc[~((candles["symbol"] == "BTC-USD") & (candles["timestamp"] == last_ts))]

    out_dir = tmp_path / "signals"
    out_dir.mkdir()
    sentinel = out_dir / "existing.json"
    sentinel.write_text('{"keep":true}', encoding="utf-8")
    paper_log = tmp_path / "paper.jsonl"
    paper_log.write_bytes(b'{"sentinel":1}\n')

    with pytest.raises(ValueError, match="BTC-USD has no closed daily candle"):
        generate_live_snapshot(
            panel_df=panel,
            hl_active=_make_hl_active(panel),
            hl_candles_df=candles,
            out_dir=out_dir,
            paper_log_path=paper_log,
            now_utc=now_utc,
        )

    assert [p.name for p in out_dir.iterdir()] == ["existing.json"]
    assert sentinel.read_text(encoding="utf-8") == '{"keep":true}'
    assert paper_log.read_bytes() == b'{"sentinel":1}\n'


def test_stale_hl_candles_earlier_than_panel_fails_closed_without_writing(tmp_path: Path) -> None:
    panel = _build_synthetic_panel(n_days=90)
    last_ts = pd.to_datetime(panel["timestamp"], utc=True).max()
    now_utc = last_ts + pd.Timedelta(days=1, hours=12)
    stale_cutoff = last_ts - pd.Timedelta(days=3)
    candles = _make_hl_candles(panel, quote_volume=5_000_000.0)
    candles = candles.loc[candles["timestamp"] <= stale_cutoff]

    out_dir = tmp_path / "signals"
    paper_log = tmp_path / "paper.jsonl"

    with pytest.raises(ValueError, match="earlier than latest Binance panel date"):
        generate_live_snapshot(
            panel_df=panel,
            hl_active=_make_hl_active(panel),
            hl_candles_df=candles,
            out_dir=out_dir,
            paper_log_path=paper_log,
            now_utc=now_utc,
        )

    assert not out_dir.exists()
    assert not paper_log.exists()


@pytest.mark.parametrize("failing_coins", [{"CRV", "BNB", "XLM"}, {"BTC", "CRV", "BNB", "XLM", "SOL"}])
def test_update_hl_candles_cache_raises_on_fetch_failure_without_writing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing_coins: set[str],
) -> None:
    import httpx

    from scripts.live_carry_snapshot import update_hl_candles_cache

    def _fake_post(self: httpx.Client, url: str, json: dict[str, object], **kwargs: object) -> httpx.Response:
        req = httpx.Request("POST", url)
        coin = str(json["req"]["coin"])  # type: ignore[index]
        if coin in failing_coins:
            return httpx.Response(502, request=req, text="bad gateway")
        ts_ms = int(pd.Timestamp("2026-12-27T00:00:00Z").timestamp() * 1000)
        return httpx.Response(
            200,
            request=req,
            json=[{"t": ts_ms, "o": "10", "h": "11", "l": "9", "c": "10", "v": "500000", "n": 100}],
        )

    monkeypatch.setattr(httpx.Client, "post", _fake_post)
    cache_path = tmp_path / "live_hl_candles_1d.parquet"

    with pytest.raises(RuntimeError, match="candleSnapshot fetch failed") as exc_info:
        update_hl_candles_cache(
            sorted({"BTC", "CRV", "BNB", "XLM", "SOL"}),
            seed_path=tmp_path / "no_seed.parquet",
            cache_path=cache_path,
            now_utc=pd.Timestamp("2026-12-28T14:00:00Z"),
            retry_backoff_s=0.0,
        )

    msg = str(exc_info.value)
    for coin in failing_coins:
        assert coin in msg
    assert not cache_path.exists()


def test_update_hl_candles_cache_logs_empty_200_and_marks_coin_ineligible(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import httpx

    from scripts.live_carry_snapshot import update_hl_candles_cache

    panel = _build_synthetic_panel(n_days=90)
    last_ts = pd.to_datetime(panel["timestamp"], utc=True).max()
    now_utc = last_ts + pd.Timedelta(days=1, hours=12)
    base_candles = _make_hl_candles(panel, quote_volume=5_000_000.0)
    seed_path = tmp_path / "seed.parquet"
    # Seed through day t-1 for all coins, omitting day t for SOL to confirm 200 [] marks it ineligible.
    base_candles.loc[base_candles["timestamp"] < last_ts].to_parquet(seed_path, index=False)
    cache_path = tmp_path / "live_hl_candles_1d.parquet"
    coins = sorted(panel["symbol"].str.replace("-USD", "", regex=False).unique())
    empty_coin = "SOL" if "SOL" in coins else coins[-1]
    empty_sym = f"{empty_coin}-USD"
    ts_ms = int(last_ts.timestamp() * 1000)

    def _fake_post(self: httpx.Client, url: str, json: dict[str, object], **kwargs: object) -> httpx.Response:
        req = httpx.Request("POST", url)
        coin = str(json["req"]["coin"])  # type: ignore[index]
        if coin == empty_coin:
            return httpx.Response(200, request=req, json=[])
        return httpx.Response(
            200,
            request=req,
            json=[{"t": ts_ms, "o": "10", "h": "11", "l": "9", "c": "10", "v": "500000", "n": 100}],
        )

    monkeypatch.setattr(httpx.Client, "post", _fake_post)
    updated = update_hl_candles_cache(
        coins,
        seed_path=seed_path,
        cache_path=cache_path,
        now_utc=now_utc,
        retry_backoff_s=0.0,
    )
    captured = capsys.readouterr().out
    assert empty_coin in captured
    assert "no closed daily bar" in captured
    assert cache_path.exists()

    summary = generate_live_snapshot(
        panel_df=panel,
        hl_active=_make_hl_active(panel),
        hl_candles_df=updated,
        out_dir=tmp_path / "signals",
        paper_log_path=tmp_path / "paper.jsonl",
        now_utc=now_utc,
    )
    by_sym = {r["symbol"]: r for r in summary["rankings"]}
    if empty_sym in by_sym:
        assert by_sym[empty_sym]["hl_eligible"] is False
        assert by_sym[empty_sym]["score"] is None


# --- Binance Vision downloads: fail closed -------------------------------------------------------

_BN_SYMS = ("BTCUSDT", "CRVUSDT", "BNBUSDT", "XLMUSDT", "SOLUSDT")
_BN_NOW = pd.Timestamp("2026-12-28T14:00:00Z")  # newest closed (expected) day = 2026-12-27


def _zip_csv(rows: list[list[object]]) -> bytes:
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("data.csv", "\n".join(",".join(str(v) for v in row) for row in rows))
    return buf.getvalue()


def _bn_archive(url: str) -> bytes:
    """Build a valid daily kline / premium ZIP for a Binance Vision URL."""
    day = pd.Timestamp(url[-len("2026-12-27.zip") : -len(".zip")], tz="UTC")
    is_premium = "premiumIndexKlines" in url
    hours = 24 if "/1h/" in url else 1
    px = [0.0002] * 4 if is_premium else [10, 11, 9, 10]
    rows = []
    for h in range(hours):
        ms = int((day + pd.Timedelta(hours=h)).timestamp() * 1000)
        rows.append([ms, *px, 1000, ms + 1, 1_000_000, 100, 500, 500_000, 0])
    return _zip_csv(rows)


def _patch_binance(monkeypatch: pytest.MonkeyPatch, respond) -> list[str]:
    """Route every GET through `respond(url)` -> status code, exception, or None (valid archive)."""
    import httpx

    calls: list[str] = []

    def _fake_get(self: httpx.Client, url: str, **kwargs: object) -> httpx.Response:
        calls.append(url)
        req = httpx.Request("GET", url)
        result = respond(url)
        if isinstance(result, Exception):
            raise result
        if result is not None:
            return httpx.Response(result, request=req)
        return httpx.Response(200, request=req, content=_bn_archive(url))

    monkeypatch.setattr(httpx.Client, "get", _fake_get)
    monkeypatch.setattr("scripts.live_carry_snapshot.time.sleep", lambda s: None)
    return calls


def _bn_bars(start: str, end: str, symbols: tuple[str, ...] = _BN_SYMS) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"timestamp": ts, "symbol": s.replace("USDT", "-USD"), "raw_symbol": s, "close": 10.0}
            for ts in pd.date_range(start, end, freq="D", tz="UTC")
            for s in symbols
        ]
    )


def _run_bn_update(cache: Path, **kwargs: object) -> pd.DataFrame:
    from scripts.live_carry_snapshot import update_binance_delta_cache

    return update_binance_delta_cache(
        _bn_bars("2026-12-20", "2026-12-24"), delta_cache_path=cache, symbols=_BN_SYMS, now_utc=_BN_NOW, **kwargs
    )


def _seed_bn_cache(tmp_path: Path, *, drop_last: tuple[str, ...] = _BN_SYMS) -> Path:
    """Cache through 12-27, minus the last day for `drop_last`."""
    bars = _bn_bars("2026-12-25", "2026-12-27")
    last = bars["timestamp"] == bars["timestamp"].max()
    cache = tmp_path / "live_delta_1d.parquet"
    bars.loc[~(last & bars["raw_symbol"].isin(drop_last))].to_parquet(cache, index=False)
    return cache


def _is_missing(url: str, coins: set[str], day: str = "2026-12-27") -> bool:
    return day in url and any(f"/{c}USDT/" in url for c in coins)


def test_download_zip_returns_none_only_for_404(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from scripts.live_carry_snapshot import _download_zip_csv_bytes

    url = "https://x/BTCUSDT-1d-2026-12-27.zip"
    with httpx.Client() as client:
        calls = _patch_binance(monkeypatch, lambda u: 404)
        assert _download_zip_csv_bytes(client, url) is None
        assert len(calls) == 1
        # 200 yields an empty body here, i.e. a corrupt ZIP.
        for failure in (502, 403, httpx.ConnectTimeout("timed out"), 200):
            calls = _patch_binance(monkeypatch, lambda u, f=failure: f)
            with pytest.raises(RuntimeError, match="download failed after 3 attempts"):
                _download_zip_csv_bytes(client, url)
            assert len(calls) == 3
        # One transient failure is retried, not fatal.
        flaky = iter([502, None])
        _patch_binance(monkeypatch, lambda u: next(flaky))
        assert _download_zip_csv_bytes(client, url)


@pytest.mark.parametrize("coins", [set(), {"BTC"}, {"CRV", "BNB", "XLM"}])
def test_binance_fetch_failure_raises_without_writing_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, coins: set[str]
) -> None:
    cache = _seed_bn_cache(tmp_path)
    before = cache.read_bytes()
    # An empty set means a total outage.
    _patch_binance(monkeypatch, lambda u: 502 if not coins or _is_missing(u, coins) else None)
    with pytest.raises(RuntimeError, match="delta fetch failed") as exc_info:
        _run_bn_update(cache)
    for coin in coins or {s.replace("USDT", "") for s in _BN_SYMS}:
        assert f"{coin}USDT" in str(exc_info.value)
    assert cache.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == [cache.name]


@pytest.mark.parametrize("path_part", ["/klines/", "/premiumIndexKlines/"])
@pytest.mark.parametrize("coins", [{"BTC"}, {"CRV", "BNB", "XLM"}])
def test_partly_published_day_raises_without_writing_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, coins: set[str], path_part: str
) -> None:
    cache = _seed_bn_cache(tmp_path)
    before = cache.read_bytes()
    _patch_binance(monkeypatch, lambda u: 404 if path_part in u and _is_missing(u, coins) else None)
    # BTC is required even when the caller's tradable set omits it.
    with pytest.raises(RuntimeError, match="2026-12-27 is incomplete") as exc_info:
        _run_bn_update(cache, required_symbols={"CRV-USD", "BNB-USD", "XLM-USD", "SOL-USD"})
    for coin in coins:
        assert f"{coin}-USD" in str(exc_info.value)
    assert "SOL-USD" not in str(exc_info.value)
    assert cache.read_bytes() == before


def test_coin_not_tradable_on_hyperliquid_may_be_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = _seed_bn_cache(tmp_path)
    _patch_binance(monkeypatch, lambda u: 404 if _is_missing(u, {"XLM"}) else None)
    out = _run_bn_update(cache, required_symbols={"BTC-USD", "CRV-USD", "BNB-USD", "SOL-USD"})
    last = out.loc[out["timestamp"] == pd.Timestamp("2026-12-27", tz="UTC"), "symbol"]
    assert set(last) == {"BTC-USD", "CRV-USD", "BNB-USD", "SOL-USD"}


def test_day_unpublished_for_every_coin_reports_older_date(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cache = _seed_bn_cache(tmp_path)
    _patch_binance(monkeypatch, lambda u: 404 if "2026-12-27" in u else None)
    out = _run_bn_update(cache)
    assert out["timestamp"].max() == pd.Timestamp("2026-12-26", tz="UTC")
    printed = capsys.readouterr().out
    assert "[STALE]" in printed and "2026-12-27" in printed and "2026-12-26" in printed


def test_same_day_rerun_fills_only_the_missing_coins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = _seed_bn_cache(tmp_path, drop_last=("CRVUSDT", "XLMUSDT"))
    calls = _patch_binance(monkeypatch, lambda u: None)
    out = _run_bn_update(cache)
    last = out.loc[out["timestamp"] == pd.Timestamp("2026-12-27", tz="UTC"), "symbol"]
    assert set(last) == {s.replace("USDT", "-USD") for s in _BN_SYMS}
    assert calls and all("/CRVUSDT/" in u or "/XLMUSDT/" in u for u in calls)

    # Complete cache: no further requests.
    calls.clear()
    _run_bn_update(cache)
    assert calls == []


def test_delisted_coin_blocks_one_book_date_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # CRV's last bar is 12-25, so on 12-27 it is no longer a "had a bar yesterday" coin.
    cache = _seed_bn_cache(tmp_path)
    bars = pd.read_parquet(cache)
    bars.loc[~((bars["raw_symbol"] == "CRVUSDT") & (bars["timestamp"] > pd.Timestamp("2026-12-25", tz="UTC")))].to_parquet(
        cache, index=False
    )
    _patch_binance(
        monkeypatch, lambda u: 404 if _is_missing(u, {"CRV"}) or _is_missing(u, {"CRV"}, "2026-12-26") else None
    )
    out = _run_bn_update(cache)
    assert out["timestamp"].max() == pd.Timestamp("2026-12-27", tz="UTC")


@pytest.mark.parametrize("mode", ["missing_bar", "nan_score"])
def test_binance_btc_unusable_on_book_date_fails_closed(tmp_path: Path, mode: str) -> None:
    panel = _build_synthetic_panel(n_days=90)
    last_ts = pd.to_datetime(panel["timestamp"], utc=True).max()
    candles = _make_hl_candles(panel)
    btc = panel["symbol"] == "BTC-USD"
    if mode == "missing_bar":
        panel = panel.loc[~(btc & (pd.to_datetime(panel["timestamp"], utc=True) == last_ts))]
    else:
        panel.loc[btc, "quote_volume"] = 1_000.0  # below the Binance 30d volume rule -> NaN score
    with pytest.raises(ValueError, match="Binance BTC-USD has no (bar|valid score)"):
        generate_live_snapshot(
            panel_df=panel,
            hl_active=_make_hl_active(panel),
            hl_candles_df=candles,
            out_dir=tmp_path / "sig",
            paper_log_path=tmp_path / "paper.jsonl",
            now_utc=last_ts + pd.Timedelta(days=1, hours=12),
        )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("status", [502, 404])
def test_main_binance_failure_changes_no_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    """CLI path: tradable coins reach the coverage check, and nothing on disk changes on failure."""
    import scripts.live_carry_snapshot as live

    today = pd.Timestamp.now(tz="UTC").floor("D")
    days = [(today - pd.Timedelta(days=n)).strftime("%Y-%m-%d") for n in (6, 3, 2, 1)]
    base_path, cache = tmp_path / "base.parquet", tmp_path / "delta.parquet"
    _bn_bars(days[0], days[1]).to_parquet(base_path, index=False)
    _bn_bars(days[2], days[2]).to_parquet(cache, index=False)
    out_dir, paper_log = tmp_path / "sig", tmp_path / "paper.jsonl"
    out_dir.mkdir()
    (out_dir / "rankings_latest.json").write_text("{}", encoding="utf-8")
    paper_log.write_text('{"sentinel":1}\n', encoding="utf-8")

    _patch_binance(monkeypatch, lambda u: status if _is_missing(u, {"CRV"}, days[3]) else None)
    monkeypatch.setattr(live, "fetch_hyperliquid_active_universe", lambda: {"BTC-USD": {}, "CRV-USD": {}})
    hl_cache = tmp_path / "hl.parquet"
    monkeypatch.setattr(
        "sys.argv",
        ["x", "--panel-path", str(base_path), "--delta-cache", str(cache), "--out-dir", str(out_dir),
         "--paper-log", str(paper_log), "--hl-candle-cache", str(hl_cache)],
    )
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(RuntimeError, match="CRV"):
        live.main()
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


def test_hl_response_with_only_an_old_bar_is_logged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import httpx

    from scripts.live_carry_snapshot import update_hl_candles_cache

    def _fake_post(self: httpx.Client, url: str, json: dict[str, object], **kwargs: object) -> httpx.Response:
        day = "2026-12-26" if json["req"]["coin"] == "CRV" else "2026-12-27"  # type: ignore[index]
        bar = {"t": int(pd.Timestamp(day, tz="UTC").timestamp() * 1000), "o": "10", "h": "11", "l": "9", "c": "10", "v": "5", "n": 1}
        return httpx.Response(200, request=httpx.Request("POST", url), json=[bar])

    monkeypatch.setattr(httpx.Client, "post", _fake_post)
    update_hl_candles_cache(
        ["BTC", "CRV"], seed_path=tmp_path / "none.parquet", cache_path=tmp_path / "hl.parquet", now_utc=_BN_NOW
    )
    printed = capsys.readouterr().out
    assert "CRV: 200 OK with no closed daily bar for 2026-12-27 (newest returned: 2026-12-26)" in printed
    assert "BTC:" not in printed


def test_main_prices_the_book_after_signal_data_is_downloaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import scripts.live_carry_snapshot as live

    base = tmp_path / "base.parquet"
    _bn_bars("2026-12-20", "2026-12-24").to_parquet(base, index=False)
    order: list[str] = []
    passed: dict[str, object] = {}

    def _universe() -> dict[str, dict[str, object]]:
        order.append("marks")
        return {"BTC-USD": {"hl_coin": "BTC", "hl_mark_px": float(len(order))}}

    monkeypatch.setattr(live, "fetch_hyperliquid_active_universe", _universe)
    monkeypatch.setattr(live, "update_binance_delta_cache", lambda *a, **k: order.append("binance") or pd.DataFrame())
    monkeypatch.setattr(live, "update_hl_candles_cache", lambda *a, **k: order.append("candles") or pd.DataFrame())
    monkeypatch.setattr(live, "generate_live_snapshot", lambda **k: passed.update(k) or {})
    monkeypatch.setattr(live, "_print_summary", lambda summary: None)
    monkeypatch.setattr("sys.argv", ["x", "--panel-path", str(base)])
    live.main()

    assert order == ["marks", "binance", "candles", "marks"]
    assert passed["hl_active"]["BTC-USD"]["hl_mark_px"] == 4.0  # type: ignore[index]
    assert passed["prices_at_utc"]
