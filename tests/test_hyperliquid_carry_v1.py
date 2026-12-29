"""Unit tests for Hyperliquid USD-M perp fetcher and causal carry replay spec."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.hyperliquid_carry_v1.cross_venue_check import same_coin_days
from experiments.hyperliquid_carry_v1.fetch_data import (
    aggregate_hl_funding,
    aggregate_hl_funding_df,
    hl_to_dashboard_symbol,
    parse_hl_candles,
    select_universe,
)
from experiments.hyperliquid_carry_v1.spec import get_spec
from src.research.runner import run_worker


def _ms(iso_utc: str) -> int:
    dt = datetime.fromisoformat(iso_utc.replace("Z", "+00:00")).astimezone(timezone.utc)
    return int(dt.timestamp() * 1000)


def test_hl_symbol_mapping() -> None:
    assert hl_to_dashboard_symbol("BTC") == "BTC-USD"
    assert hl_to_dashboard_symbol("kPEPE") == "KPEPE-USD"
    assert hl_to_dashboard_symbol(" eth ") == "ETH-USD"


def test_aggregate_hl_funding_exact_causal_midnight_boundary() -> None:
    # Settlements with realistic +ms jitter matching live Hyperliquid responses.
    raw = [
        # Day D+1 00:00 UTC -> already settled right at D close; must map to fwd(D-1), NOT fwd(D).
        {"coin": "BTC", "fundingRate": "0.0010", "premium": "0.0020", "time": _ms("2025-01-02T00:00:00.050Z")},
        # Day D+1 01:00 UTC -> strictly post-entry for bar D (entered at D close / D+1 00:00).
        {"coin": "BTC", "fundingRate": "0.0002", "premium": "0.0004", "time": _ms("2025-01-02T01:00:00.030Z")},
        # Day D+1 23:00 UTC -> post-entry for bar D.
        {"coin": "BTC", "fundingRate": "0.0003", "premium": "0.0006", "time": _ms("2025-01-02T23:00:00.120Z")},
        # Day D+2 00:00 UTC -> closing settlement of bar D's 24h holding window; maps to fwd(D).
        {"coin": "BTC", "fundingRate": "0.0004", "premium": "0.0008", "time": _ms("2025-01-03T00:00:00.015Z")},
    ]
    out = aggregate_hl_funding(raw).set_index("timestamp")
    d0 = pd.Timestamp("2025-01-01T00:00:00Z")
    d1 = pd.Timestamp("2025-01-02T00:00:00Z")
    d2 = pd.Timestamp("2025-01-03T00:00:00Z")

    assert out.loc[d0, "fwd_funding_1d"] == pytest.approx(0.0002 + 0.0003 + 0.0004, abs=1e-12)
    assert out.loc[d1, "funding_1d"] == pytest.approx(0.0010 + 0.0002 + 0.0003, abs=1e-12)
    assert out.loc[d1, "basis_close"] == pytest.approx(0.0006, abs=1e-12)
    assert out.loc[d2, "funding_1d"] == pytest.approx(0.0004, abs=1e-12)
    # D+1 00:00 belongs to entry day D-1 (2024-12-31).
    assert out.loc[pd.Timestamp("2024-12-31T00:00:00Z"), "fwd_funding_1d"] == pytest.approx(0.0010, abs=1e-12)


def test_parse_hl_candles_drops_zero_volume_and_computes_quote_volume() -> None:
    raw = [
        {"t": _ms("2025-01-01T00:00:00Z"), "o": "100", "h": "105", "l": "99", "c": "102", "v": "10", "n": 50},
        {"t": _ms("2025-01-02T00:00:00Z"), "o": "102", "h": "102", "l": "102", "c": "102", "v": "0", "n": 0},
        {"t": _ms("2025-01-03T00:00:00Z"), "o": "102", "h": "110", "l": "101", "c": "108", "v": "5", "n": 25},
    ]
    df = parse_hl_candles(raw, "SOL")
    assert len(df) == 2
    assert df["symbol"].tolist() == ["SOL-USD", "SOL-USD"]
    assert df["quote_volume"].tolist() == pytest.approx([1020.0, 540.0])


def test_select_universe_prioritizes_binance_overlaps_and_keeps_btc() -> None:
    meta = [
        {
            "universe": [
                {"name": "NEWCOIN"},
                {"name": "ETH"},
                {"name": "FTT", "isDelisted": True},
                {"name": "BTC"},
            ]
        },
        [
            {"dayNtlVlm": "50000000"},
            {"dayNtlVlm": "10000000"},
            {"dayNtlVlm": "0"},
            {"dayNtlVlm": "1000000"},
        ],
    ]
    sel = select_universe(meta, max_coins=3)
    coins = [e["coin"] for e in sel]
    assert "BTC" in coins
    assert "ETH" in coins
    assert "FTT" in coins
    assert "NEWCOIN" not in coins


def test_aggregate_hl_funding_df_filters_hip3_dex_and_preserves_midnight_boundary() -> None:
    raw = pd.DataFrame(
        [
            {"coin": "BTC", "dex": "", "timestamp": "2025-01-02T00:00:00.050Z", "funding_rate": 0.0010, "premium": 0.0020},
            {"coin": "BTC", "dex": None, "timestamp": "2025-01-02T01:00:00.030Z", "funding_rate": 0.0002, "premium": 0.0004},
            {"coin": "BTC", "dex": "", "timestamp": "2025-01-03T00:00:00.015Z", "funding_rate": 0.0004, "premium": 0.0008},
            # HIP-3 builder dex row must be excluded from native perp universe.
            {"coin": "BTC", "dex": "xyz", "timestamp": "2025-01-02T02:00:00.010Z", "funding_rate": 0.9999, "premium": 0.9999},
            {"coin": "SOL", "dex": "", "timestamp": "2025-01-02T05:00:00.010Z", "funding_rate": 0.0005, "premium": 0.0005},
        ]
    )
    out = aggregate_hl_funding_df(raw, allowed_coins={"BTC"})
    assert set(out["coin"].unique()) == {"BTC"}
    idx = out.set_index("timestamp")
    assert idx.loc[pd.Timestamp("2025-01-01T00:00:00Z"), "fwd_funding_1d"] == pytest.approx(0.0002 + 0.0004, abs=1e-12)
    assert idx.loc[pd.Timestamp("2024-12-31T00:00:00Z"), "fwd_funding_1d"] == pytest.approx(0.0010, abs=1e-12)
    assert idx.loc[pd.Timestamp("2025-01-02T00:00:00Z"), "funding_1d"] == pytest.approx(0.0012, abs=1e-12)


def test_same_coin_days_blanks_scores_but_keeps_rows() -> None:
    ts = pd.Timestamp("2025-01-01", tz="UTC")
    keys = pd.DataFrame({"timestamp": ts, "symbol": ["BOTH", "BN_ONLY", "HL_ONLY"]})
    hl = keys.assign(carry=[1.0, float("nan"), 3.0], carry_basis=[1.0, float("nan"), 3.0])
    bn = keys.assign(carry=[4.0, 5.0, float("nan")], carry_basis=[4.0, 5.0, float("nan")], carry_taker=[4.0, 5.0, float("nan")])
    out = same_coin_days(keys.assign(realized_return=0.01), hl, bn).set_index("symbol")
    assert list(out.index) == ["BOTH", "BN_ONLY", "HL_ONLY"]
    assert out["realized_return"].notna().all()  # still-held coins keep their returns
    assert out.loc["BOTH", ["carry_hl", "carry_bn", "carry_taker"]].tolist() == [1.0, 4.0, 4.0]
    scores = [c for c in out.columns if c.startswith("carry")]
    assert out.loc[["BN_ONLY", "HL_ONLY"], scores].isna().all().all()


def test_hyperliquid_carry_v1_smoke_runs_end_to_end(tmp_path: Path) -> None:
    spec = get_spec()
    shard_path = run_worker(spec, tmp_path, smoke=True, unlock_holdout=False)
    df = pd.read_csv(shard_path)
    assert len(df) == 1
    assert df.loc[0, "exp_id"] == "hyperliquid_carry_v1"
    assert df.loc[0, "beta_col"] == "btc_beta_30d"
    assert df.loc[0, "beta_hedge_symbol"] == "BTC-USD"
    assert not bool(df.loc[0, "holdout_unlocked"])
    assert np.isfinite(float(df.loc[0, "net_sharpe"]))


def test_delay_returns_shifts_only_over_contiguous_dates() -> None:
    from experiments.hyperliquid_carry_v1.cross_venue_check import delay_returns
    from src.research.contract import REALIZED_RETURN_COL

    days = pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-05"], utc=True)
    panel = pd.DataFrame({"symbol": "A-USD", "timestamp": days, "score": 1.0, REALIZED_RETURN_COL: [0.1, 0.2, 0.3, 0.4]})

    one = delay_returns(panel, 1)
    two = delay_returns(panel, 2)

    np.testing.assert_allclose(one[REALIZED_RETURN_COL], [0.2, 0.3, np.nan, np.nan])
    np.testing.assert_allclose(two[REALIZED_RETURN_COL], [0.3, np.nan, np.nan, np.nan])
    assert one["score"].tolist() == [1.0] * 4


def test_cross_venue_csv_records_delay_cases() -> None:
    from experiments.hyperliquid_carry_v1.cross_venue_check import OUT_PATH

    df = pd.read_csv(OUT_PATH)
    for days, cost, sharpe in ((1, "10bp", 0.949), (1, "19bp", 0.699), (2, "10bp", 0.758), (2, "19bp", 0.510)):
        row = df.loc[(df["case"] == f"same_coin_days_delay_{days}d") & (df["cost"] == cost)]
        assert row["net_sharpe"].tolist() == [pytest.approx(sharpe, abs=5e-4)]


def test_purge_blanks_only_returns_priced_in_the_holdout() -> None:
    from experiments.hyperliquid_carry_v1.cross_venue_check import purge_holdout_priced
    from src.research.contract import REALIZED_RETURN_COL

    days = pd.date_range("2025-10-29", "2025-11-02", tz="UTC")
    full = pd.DataFrame({"symbol": "A-USD", "timestamp": days, "fwd_return": 0.1, REALIZED_RETURN_COL: 0.1})
    dev = full.loc[full["timestamp"] < "2025-11-01"].reset_index(drop=True)

    out = purge_holdout_priced(dev, full)

    np.testing.assert_allclose(out[REALIZED_RETURN_COL], [0.1, 0.1, np.nan])
    np.testing.assert_allclose(out["fwd_return"], [0.1, 0.1, np.nan])
    assert dev[REALIZED_RETURN_COL].notna().all()


def test_delayed_vol_scale_ignores_returns_unknown_at_signal_time() -> None:
    """One day late, day D's size must not react to the return that ends on day D+1."""
    from experiments.crypto_carry_v2.spec import LONG_BLOCK_COL, RAW_VOL_COL
    from experiments.crypto_carry_v3.spec import BETA_30_COL, HEDGE_SYMBOL
    from experiments.hyperliquid_carry_v1.cross_venue_check import delay_returns
    from src.research.contract import REALIZED_RETURN_COL
    from src.research.validation import long_short_bucket_metrics

    rng = np.random.default_rng(0)
    days = pd.date_range("2025-01-01", periods=60, tz="UTC")
    symbols = [HEDGE_SYMBOL, *[f"C{i}-USD" for i in range(9)]]
    panel = pd.DataFrame([(d, s) for d in days for s in symbols], columns=["timestamp", "symbol"])
    panel["score"] = rng.normal(size=len(panel))
    panel[REALIZED_RETURN_COL] = rng.normal(0.0, 0.05, size=len(panel))
    panel = panel.assign(**{RAW_VOL_COL: 0.05, LONG_BLOCK_COL: False, BETA_30_COL: 1.0})
    book_day = days[40]

    def scale(p: pd.DataFrame, lag: int) -> float:
        _, w = long_short_bucket_metrics(
            delay_returns(p, 1), target_col=REALIZED_RETURN_COL, vol_col=RAW_VOL_COL, long_block_col=LONG_BLOCK_COL,
            tranche_days=3, target_vol_ann=0.15, beta_col=BETA_30_COL, beta_hedge_symbol=HEDGE_SYMBOL,
            vol_target_lag=lag, return_weights=True,
        )
        return float(w.loc[pd.to_datetime(w["timestamp"], utc=True) == book_day, "vol_scale"].iloc[0])

    # The return earned from book_day's close is unknown when book_day's signal is computed.
    shocked = panel.copy()
    shocked.loc[shocked["timestamp"] == book_day, REALIZED_RETURN_COL] *= 10
    assert scale(shocked, 0) != pytest.approx(scale(panel, 0))
    assert scale(shocked, 1) == pytest.approx(scale(panel, 1))
