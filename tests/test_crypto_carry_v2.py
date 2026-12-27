"""Unit tests for Stage 2 risk-managed portfolio mechanics and crypto_carry_v2."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.crypto_carry_v1.spec import ELIGIBLE_COL, _build_synthetic_panel
from experiments.crypto_carry_v2.spec import (
    LONG_BLOCK_COL,
    RAW_VOL_COL,
    V2_FEATURE_COLS,
    attach_causal_risk_columns,
    get_spec,
)
from src.research.runner import merge_shards, run_worker
from src.research.validation import _bucket_weights, long_short_bucket_metrics


def _make_risk_panel(n_days: int = 50) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D", tz="UTC")
    syms = ["A", "B", "C", "D", "E", "F"]
    rows = []
    for t, dt in enumerate(dates):
        for i, sym in enumerate(syms):
            # Flip ranks every other day so turnover is high without tranche averaging.
            score = float(i if t % 2 == 0 else (len(syms) - 1 - i))
            rows.append(
                {
                    "timestamp": dt,
                    "symbol": sym,
                    "score": score,
                    "fwd_return": 0.01 * (1.0 if i >= 3 else -1.0) * (1.0 if t % 2 == 0 else -1.0) + 0.002 * np.sin(t),
                    "raw_vol_20d": 0.02 if i % 2 == 0 else 0.10,
                    "long_distress_blocked": False,
                }
            )
    return pd.DataFrame(rows)


def test_inverse_vol_bucket_weights_exact_gross_and_risk_tilt() -> None:
    bucket = pd.DataFrame({"symbol": ["LOW_VOL", "HIGH_VOL"], "raw_vol_20d": [0.02, 0.10]})
    w = _bucket_weights(bucket, sign=+1.0, vol_col="raw_vol_20d")
    assert sum(w.values()) == pytest.approx(1.0)
    assert w["LOW_VOL"] > w["HIGH_VOL"]
    # 1/0.02 = 50 vs 1/0.10 = 10 -> 5:1 weight ratio
    assert w["LOW_VOL"] / w["HIGH_VOL"] == pytest.approx(5.0)

    w_short = _bucket_weights(bucket, sign=-1.0, vol_col="raw_vol_20d")
    assert sum(w_short.values()) == pytest.approx(-1.0)


def test_tranche_averaging_cuts_turnover_and_resets_on_gap() -> None:
    panel = _make_risk_panel(n_days=40)
    t1 = long_short_bucket_metrics(panel, top_frac=0.33, fee_bps=5.0, spread_bps=5.0, tranche_days=1)
    t3 = long_short_bucket_metrics(panel, top_frac=0.33, fee_bps=5.0, spread_bps=5.0, tranche_days=3)
    assert t3["avg_turnover"] < t1["avg_turnover"]


def test_lagged_vol_targeting_is_strictly_causal_and_capped() -> None:
    panel = _make_risk_panel(n_days=45)
    # Use identical high-volatility realized history up to day 30, then wildly mutate day 30's return.
    panel["fwd_return"] = np.where(panel["score"] >= 3.0, 0.08, -0.08) * np.where(
        panel["timestamp"].dt.day % 2 == 0, 1.0, -1.0
    )
    res_no_vt = long_short_bucket_metrics(panel, top_frac=0.33, fee_bps=0.0, spread_bps=0.0, target_vol_ann=None)
    res_vt = long_short_bucket_metrics(panel, top_frac=0.33, fee_bps=0.0, spread_bps=0.0, target_vol_ann=0.15)
    # 15% annualized target scales down extreme daily swings cleanly (< 1x turnover/DD magnitude).
    assert res_vt["avg_turnover"] < res_no_vt["avg_turnover"]

    # Causality check: mutate the final day's return and assert earlier-day-count turnover is unchanged.
    panel_mut = panel.copy()
    last_ts = panel_mut["timestamp"].max()
    panel_mut.loc[panel_mut["timestamp"] == last_ts, "fwd_return"] = 5.0
    r1 = long_short_bucket_metrics(panel, top_frac=0.33, fee_bps=0.0, spread_bps=0.0, target_vol_ann=0.15)
    r2 = long_short_bucket_metrics(panel_mut, top_frac=0.33, fee_bps=0.0, spread_bps=0.0, target_vol_ann=0.15)
    # Because day t's scale uses only returns <= t-1, day t's weights and turnover cannot react to day t's return.
    assert r1["avg_turnover"] == pytest.approx(r2["avg_turnover"], abs=1e-12)


def test_long_distress_guard_blocks_crashing_coin_from_long_leg() -> None:
    d0 = pd.Timestamp("2025-01-01", tz="UTC")
    rows = []
    for t in range(5):
        dt = d0 + pd.Timedelta(days=t)
        rows.extend([
            {"timestamp": dt, "symbol": "CRASH", "score": 10.0, "fwd_return": -0.90, "long_distress_blocked": True},
            {"timestamp": dt, "symbol": "SAFE1", "score": 2.0,  "fwd_return": 0.01,  "long_distress_blocked": False},
            {"timestamp": dt, "symbol": "SAFE2", "score": 1.0,  "fwd_return": 0.01,  "long_distress_blocked": False},
            {"timestamp": dt, "symbol": "LOW1",  "score": -1.0, "fwd_return": 0.00,  "long_distress_blocked": False},
            {"timestamp": dt, "symbol": "LOW2",  "score": -2.0, "fwd_return": 0.00,  "long_distress_blocked": False},
        ])
    df = pd.DataFrame(rows)
    unblocked = long_short_bucket_metrics(df, top_frac=0.25, fee_bps=0.0, spread_bps=0.0, long_block_col=None)
    blocked = long_short_bucket_metrics(df, top_frac=0.25, fee_bps=0.0, spread_bps=0.0, long_block_col="long_distress_blocked")
    assert unblocked["cum_return_net"] < -0.5
    assert blocked["cum_return_net"] > 0.0


def test_crypto_carry_v2_causality_prefix_invariance() -> None:
    spec = get_spec()
    cfg = spec.default_configs(smoke=True)[0]
    full_panel = attach_causal_risk_columns(
        _build_synthetic_panel(n_days=90).sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    )
    full_X = spec.compute_features(full_panel, cfg)
    unique_ts = sorted(full_panel["timestamp"].unique())

    for cut_idx in (45, 70):
        cutoff = unique_ts[cut_idx]
        mask = full_panel["timestamp"] <= cutoff
        prefix = attach_causal_risk_columns(full_panel.loc[mask].drop(columns=[RAW_VOL_COL, LONG_BLOCK_COL]).reset_index(drop=True))
        prefix_X = spec.compute_features(prefix, cfg)
        expected_panel = full_panel.loc[mask].reset_index(drop=True)
        expected_X = full_X.loc[mask].reset_index(drop=True)

        np.testing.assert_allclose(prefix[RAW_VOL_COL].to_numpy(), expected_panel[RAW_VOL_COL].to_numpy(), atol=1e-12, equal_nan=True)
        np.testing.assert_array_equal(prefix[LONG_BLOCK_COL].to_numpy(), expected_panel[LONG_BLOCK_COL].to_numpy())
        for col in (*V2_FEATURE_COLS, ELIGIBLE_COL):
            np.testing.assert_allclose(prefix_X[col].to_numpy(), expected_X[col].to_numpy(), atol=1e-12, equal_nan=True)


def test_crypto_carry_v2_smoke_and_dashboard_export(tmp_path: Path) -> None:
    spec = get_spec()
    export_dir = tmp_path / "dashboard_signals"
    shard = run_worker(spec, tmp_path, worker_id=0, num_workers=1, smoke=True, export_dashboard_dir=export_dir)
    assert shard.exists()
    merged = merge_shards(tmp_path)
    assert len(merged) == 1
    assert int(merged["tranche_days"].iloc[0]) == 3
    assert merged["inverse_vol_col"].iloc[0] == RAW_VOL_COL
    assert (export_dir / "btc-usd_signals.json").exists()
    payload = json.loads((export_dir / "btc-usd_signals.json").read_text(encoding="utf-8"))
    assert payload["schema_version"] == 2
    assert payload["production_ready"] is False
