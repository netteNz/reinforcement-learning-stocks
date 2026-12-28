"""Unit tests for causal BTC-beta hedging and crypto_carry_v3."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.crypto_carry_v1.spec import _build_synthetic_panel
from experiments.crypto_carry_v3.spec import (
    BETA_30_COL,
    BETA_60_COL,
    HEDGE_SYMBOL,
    attach_causal_btc_betas,
    get_spec,
)
from src.research.runner import merge_shards, run_worker
from src.research.validation import long_short_bucket_metrics


def test_attach_causal_btc_betas_is_strictly_prefix_invariant() -> None:
    full = _build_synthetic_panel(n_days=90).sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    full_b = attach_causal_btc_betas(full, windows=(30, 60), hedge_symbol=HEDGE_SYMBOL)
    assert (full_b.loc[full_b["symbol"] == HEDGE_SYMBOL, BETA_30_COL] == 1.0).all()
    assert (full_b[BETA_30_COL].between(0.0, 2.5)).all()
    assert (full_b[BETA_60_COL].between(0.0, 2.5)).all()

    # Mutate future closes and verify earlier betas are bit-identical.
    unique_ts = sorted(full["timestamp"].unique())
    cutoff = unique_ts[55]
    mutated = full.copy()
    mutated.loc[mutated["timestamp"] > cutoff, "close"] *= 3.0
    mutated_b = attach_causal_btc_betas(mutated, windows=(30, 60), hedge_symbol=HEDGE_SYMBOL)

    pre = full["timestamp"] <= cutoff
    for col in (BETA_30_COL, BETA_60_COL):
        np.testing.assert_allclose(
            full_b.loc[pre, col].to_numpy(),
            mutated_b.loc[pre, col].to_numpy(),
            atol=1e-12,
            equal_nan=True,
        )


def test_beta_hedge_neutralizes_short_high_beta_exposure_and_charges_turnover() -> None:
    rng = np.random.default_rng(42)
    n_days = 60
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D", tz="UTC")
    btc_rets = rng.normal(0.002, 0.03, size=n_days)

    rows = []
    for t, dt in enumerate(dates):
        rb = float(btc_rets[t])
        rows.append({"timestamp": dt, "symbol": "BTC-USD", "score": 0.0, "fwd_return": rb, "btc_beta": 1.0})
        # Long bucket: beta 0.8; Short bucket: beta 1.8 -> unhedged portfolio has beta ~ -1.0!
        rows.append({"timestamp": dt, "symbol": "LOW_B1", "score": 2.0, "fwd_return": 0.8 * rb, "btc_beta": 0.8})
        rows.append({"timestamp": dt, "symbol": "HIGH_B1", "score": -2.0, "fwd_return": 1.8 * rb, "btc_beta": 1.8})
        rows.append({"timestamp": dt, "symbol": "MID1", "score": 0.1, "fwd_return": 1.0 * rb, "btc_beta": 1.0})
        rows.append({"timestamp": dt, "symbol": "MID2", "score": -0.1, "fwd_return": 1.0 * rb, "btc_beta": 1.0})
    df = pd.DataFrame(rows)

    unhedged = long_short_bucket_metrics(df, top_frac=0.25, fee_bps=0.0, spread_bps=0.0)
    hedged = long_short_bucket_metrics(
        df,
        top_frac=0.25,
        fee_bps=0.0,
        spread_bps=0.0,
        beta_col="btc_beta",
        beta_hedge_symbol="BTC-USD",
        beta_hedge_cap=1.5,
    )
    # Exact hedge removes 100% of pure-beta P&L -> ~0 cumulative return and ~0 drawdown.
    assert abs(unhedged["max_drawdown"]) > 0.10
    assert abs(hedged["cum_return_net"]) < 1e-9
    assert abs(hedged["max_drawdown"]) < 1e-9
    # Hedge adds initial BTC leg turnover.
    assert hedged["avg_turnover"] > unhedged["avg_turnover"]


def test_beta_col_none_is_backward_compatible() -> None:
    panel = _build_synthetic_panel(n_days=40)
    panel["score"] = np.random.default_rng(7).normal(size=len(panel))
    panel["fwd_return"] = np.random.default_rng(8).normal(0.0, 0.02, size=len(panel))
    base = long_short_bucket_metrics(panel, top_frac=0.25, fee_bps=5.0, spread_bps=5.0)
    explicit_none = long_short_bucket_metrics(
        panel,
        top_frac=0.25,
        fee_bps=5.0,
        spread_bps=5.0,
        beta_col=None,
        beta_hedge_symbol=None,
    )
    assert base == explicit_none


def test_crypto_carry_v3_smoke_contract(tmp_path: Path) -> None:
    spec = get_spec()
    shard = run_worker(spec, tmp_path, worker_id=0, num_workers=1, smoke=True)
    assert shard.exists()
    merged = merge_shards(tmp_path)
    assert len(merged) == 1
    assert merged["beta_col"].iloc[0] == BETA_30_COL
    assert merged["beta_hedge_symbol"].iloc[0] == HEDGE_SYMBOL
    assert bool(merged["holdout_unlocked"].iloc[0]) is False
