"""Unit tests for experiments/crypto_carry_v1 (data parsing, causality, total return)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.crypto_carry_v1.fetch_data import (
    UNIVERSE_56,
    assemble_symbol_frame,
    binance_to_dashboard_symbol,
    parse_funding_csv_bytes,
    parse_kline_csv_bytes,
    parse_premium_csv_bytes,
)
from experiments.crypto_carry_v1.spec import (
    ELIGIBLE_COL,
    FEATURE_COLS,
    _build_synthetic_panel,
    compute_forward_total_return,
    compute_realized_return,
    get_spec,
)
from src.research.runner import merge_shards, run_worker


def test_universe_56_and_symbol_mapping() -> None:
    assert len(UNIVERSE_56) == 56
    assert len(set(UNIVERSE_56)) == 56
    assert binance_to_dashboard_symbol("BTCUSDT") == "BTC-USD"
    assert binance_to_dashboard_symbol("LUNA2USDT") == "LUNA2-USD"


def test_parse_kline_headerless_and_headered_and_zombie_filter() -> None:
    headerless = (
        "1609459200000,100.0,105.0,99.0,102.0,10.0,1609545599999,1020.0,50,5.0,510.0,0\n"
        "1609545600000,102.0,102.0,102.0,102.0,0.0,1609631999999,0.0,0,0.0,0.0,0\n"
    ).encode("utf-8")
    headered = (
        "open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore\n"
        "1609459200000,100.0,105.0,99.0,102.0,10.0,1609545599999,1020.0,50,5.0,510.0,0\n"
        "1609545600000,102.0,102.0,102.0,102.0,0.0,1609631999999,0.0,0,0.0,0.0,0\n"
    ).encode("utf-8")

    df1, z1 = parse_kline_csv_bytes(headerless)
    df2, z2 = parse_kline_csv_bytes(headered)
    assert z1 == 1 and z2 == 1
    assert len(df1) == 1 and len(df2) == 1
    pd.testing.assert_frame_equal(df1, df2)

    prem_headerless = b"1609459200000,0.0005,0.001,0.0001,0.0008,0,1609545599999,0,17280,0,0,0\n"
    p_df = parse_premium_csv_bytes(prem_headerless)
    assert list(p_df.columns) == ["timestamp", "basis_close"]
    assert p_df["basis_close"].iloc[0] == pytest.approx(0.0008)


def test_funding_jitter_exact_causal_and_post_entry_boundary() -> None:
    d0 = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
    rows = [
        # Day 0 settlements (with +2..+9ms jitter)
        (int((d0 + pd.Timedelta(hours=0)).timestamp() * 1000) + 2, 8, 0.0001),
        (int((d0 + pd.Timedelta(hours=8)).timestamp() * 1000) + 5, 8, 0.0002),
        (int((d0 + pd.Timedelta(hours=16)).timestamp() * 1000) + 9, 8, 0.0003),
        # Day 1 00:00:02 (2ms after Day 0 close -> excluded from Day 0 causal & post-entry!)
        (int((d0 + pd.Timedelta(hours=24)).timestamp() * 1000) + 2, 8, 0.0010),
        # Day 1 08:00, 16:00 and Day 2 00:00 -> Day 0 post-entry fwd_funding_1d
        (int((d0 + pd.Timedelta(hours=32)).timestamp() * 1000) + 3, 8, 0.0004),
        (int((d0 + pd.Timedelta(hours=40)).timestamp() * 1000) + 4, 8, 0.0005),
        (int((d0 + pd.Timedelta(hours=48)).timestamp() * 1000) + 1, 8, 0.0006),
    ]
    csv_bytes = (
        "calc_time,funding_interval_hours,last_funding_rate\n"
        + "\n".join(f"{t},{iv},{r}" for t, iv, r in rows)
    ).encode("utf-8")
    f_df = parse_funding_csv_bytes(csv_bytes).set_index("timestamp")

    # Day 0 causal = 0.0001 + 0.0002 + 0.0003 = 0.0006
    assert f_df.loc[d0, "funding_1d"] == pytest.approx(0.0006)
    # Day 0 post-entry = 0.0004 + 0.0005 + 0.0006 = 0.0015 (excludes Day 1 00:00:02!)
    assert f_df.loc[d0, "fwd_funding_1d"] == pytest.approx(0.0015)


def test_forward_total_return_funding_sign_and_gap_nan() -> None:
    d0 = pd.Timestamp("2024-01-01", tz="UTC")
    panel = pd.DataFrame(
        {
            "timestamp": [d0, d0 + pd.Timedelta(days=1), d0 + pd.Timedelta(days=5)],
            "symbol": ["BTC-USD", "BTC-USD", "BTC-USD"],
            "close": [100.0, 110.0, 200.0],
            "fwd_funding_1d": [0.005, 0.002, 0.0],
        }
    )
    fwd_1 = compute_forward_total_return(panel, horizon_days=1)
    # Long return over day 0 -> day 1 = (110-100)/100 - 0.005 = 0.095
    assert fwd_1.iloc[0] == pytest.approx(0.095)
    # Day 1 -> Day 5 has a 4-day gap (delisting / missing bars): must be NaN, never stitched!
    assert pd.isna(fwd_1.iloc[1])
    assert pd.isna(fwd_1.iloc[2])

    # Verify assemble_symbol_frame computes taker_buy_ratio cleanly.
    k_df = pd.DataFrame(
        {
            "timestamp": [d0],
            "open": [100.0], "high": [101.0], "low": [99.0], "close": [100.0],
            "volume": [10.0], "quote_volume": [1000.0], "count": [10.0], "taker_buy_quote_volume": [600.0],
        }
    )
    assembled = assemble_symbol_frame(k_df, pd.DataFrame(), pd.DataFrame(), "BTCUSDT")
    assert assembled["symbol"].iloc[0] == "BTC-USD"
    assert assembled["taker_buy_ratio"].iloc[0] == pytest.approx(0.6)


def _closes(sym: str, start: str, closes: list[float], funding: float = 0.0) -> pd.DataFrame:
    ts = pd.date_range(start, periods=len(closes), tz="UTC")
    return pd.DataFrame({"timestamp": ts, "symbol": sym, "close": closes, "fwd_funding_1d": funding})


def test_realized_return_uses_best_known_price_for_pnl() -> None:
    panel = pd.concat(
        [
            _closes("LIVE", "2022-01-01", [100.0] * 20),
            _closes("DIES", "2022-01-01", [100.0, 80.0, 1.0], funding=0.01),
            _closes("NOFUND", "2022-01-01", [100.0, 71.0, 71.0, 71.0], funding=np.nan),
            _closes("GAP", "2022-01-01", [100.0]),
            _closes("GAP", "2022-01-05", [110.0] * 16),
            _closes("HALT", "2022-01-01", [100.0]),
            _closes("HALT", "2022-01-12", [50.0] * 9),
        ],
        ignore_index=True,
    )

    def on(ret: pd.Series, sym: str, day: str) -> float:
        mask = (panel["symbol"] == sym) & (panel["timestamp"] == pd.Timestamp(day, tz="UTC"))
        return float(ret[mask].iloc[0])

    one = compute_realized_return(panel, horizon_days=1)
    assert on(one, "NOFUND", "2022-01-01") == pytest.approx(-0.29)
    assert on(one, "GAP", "2022-01-01") == pytest.approx(0.10)
    assert np.isnan(on(one, "DIES", "2022-01-03"))  # no later price exists
    assert np.isnan(on(one, "HALT", "2022-01-01"))  # an 11-day move is not one day's return
    seven = compute_realized_return(panel, horizon_days=7)
    # Collapse inside the window: exit at the last close, less two days of funding.
    assert on(seven, "DIES", "2022-01-01") == pytest.approx(-0.99 - 0.02)
    # The window runs past the end of the whole panel: unknown, not a delisting.
    assert np.isnan(on(seven, "LIVE", "2022-01-15"))

    fwd = compute_forward_total_return(panel, horizon_days=1)
    pd.testing.assert_series_equal(one[fwd.notna()], fwd.dropna(), check_names=False)


def test_compute_features_strict_causality_prefix_invariance() -> None:
    """Truncating the panel at T must yield identical features up to T (zero look-ahead)."""
    spec = get_spec()
    cfg = spec.default_configs(smoke=True)[0]
    full_panel = _build_synthetic_panel(n_days=90).sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    full_X = spec.compute_features(full_panel, cfg)

    unique_ts = sorted(full_panel["timestamp"].unique())
    for cut_idx in (45, 70):
        cutoff = unique_ts[cut_idx]
        prefix_mask = full_panel["timestamp"] <= cutoff
        prefix_panel = full_panel.loc[prefix_mask].reset_index(drop=True)
        prefix_X = spec.compute_features(prefix_panel, cfg)
        expected = full_X.loc[prefix_mask].reset_index(drop=True)
        for col in (*FEATURE_COLS, ELIGIBLE_COL):
            np.testing.assert_allclose(
                prefix_X[col].to_numpy(dtype=np.float64),
                expected[col].to_numpy(dtype=np.float64),
                atol=1e-12,
                equal_nan=True,
                err_msg=f"Look-ahead detected in column {col} at cutoff index {cut_idx}",
            )


def test_crypto_carry_smoke_end_to_end_and_dashboard_export(tmp_path: Path) -> None:
    spec = get_spec()
    export_dir = tmp_path / "dashboard_signals"
    shard = run_worker(spec, tmp_path, worker_id=0, num_workers=1, smoke=True, export_dashboard_dir=export_dir)
    assert shard.exists()
    merged = merge_shards(tmp_path)
    assert len(merged) == 1
    assert np.isfinite(merged["mean_ic"].iloc[0])
    assert (export_dir / "btc-usd_signals.json").exists()
    payload = json.loads((export_dir / "btc-usd_signals.json").read_text(encoding="utf-8"))
    assert payload["schema_version"] == 2
    assert payload["market"] == "crypto"
    assert payload["production_ready"] is False
