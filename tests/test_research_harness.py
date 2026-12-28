"""Tests for the isolated research harness (src/research/) and v2 signal contract."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments._template.spec import get_spec
from src.research.contract import (
    ExperimentConfig,
    build_signal_export_v2,
    write_rankings_export,
    write_signal_export_v2,
)
from src.research.runner import merge_shards, run_worker, shard_configs
from src.research.validation import (
    cross_sectional_rank_ic,
    deflated_sharpe_ratio,
    enforce_holdout_vault,
    long_short_bucket_metrics,
    purged_walk_forward_splits,
)


def _make_panel(n_days: int = 80, symbols: list[str] | None = None) -> pd.DataFrame:
    syms = symbols or ["AAPL", "AMD", "BTC-USD", "ETH-USD", "NVDA", "SOL-USD"]
    dates = pd.bdate_range("2025-01-02", periods=n_days, tz="UTC")
    rows = []
    for t, dt in enumerate(dates):
        for s_idx, sym in enumerate(syms):
            # Deterministic cross-sectional signal with realistic cross-day rank noise
            # so daily Spearman ICs are strongly positive without being identically 1.0.
            sig = float(s_idx - len(syms) / 2.0) + 0.1 * np.sin(t * 0.2)
            rows.append(
                {
                    "timestamp": dt,
                    "symbol": sym,
                    "close": 100.0 + t + s_idx,
                    "score": sig,
                    "fwd_return": 0.002 * sig + 0.0025 * np.cos(t * 1.3 + s_idx * 2.1),
                }
            )
    return pd.DataFrame(rows)


def test_enforce_holdout_vault_locks_future_rows() -> None:
    panel = _make_panel(n_days=60)
    cutoff = pd.Timestamp(panel["timestamp"].sort_values().unique()[40]).strftime("%Y-%m-%d")

    dev_locked, hold_locked = enforce_holdout_vault(panel, cutoff, unlock_holdout=False)
    assert hold_locked.empty
    assert (pd.to_datetime(dev_locked["timestamp"], utc=True) < pd.Timestamp(cutoff, tz="UTC")).all()

    dev_open, hold_open = enforce_holdout_vault(panel, cutoff, unlock_holdout=True)
    assert len(dev_open) == len(dev_locked)
    assert not hold_open.empty
    assert len(dev_open) + len(hold_open) == len(panel)
    assert (pd.to_datetime(hold_open["timestamp"], utc=True) >= pd.Timestamp(cutoff, tz="UTC")).all()


def test_purged_walk_forward_splits_enforce_purge_and_embargo() -> None:
    panel = _make_panel(n_days=100)
    purge_bars = 5
    embargo_bars = 3
    splits = purged_walk_forward_splits(
        panel["timestamp"],
        n_splits=4,
        purge_bars=purge_bars,
        embargo_bars=embargo_bars,
        min_train_periods=20,
    )
    assert len(splits) == 4

    unique_ts = np.sort(pd.to_datetime(panel["timestamp"], utc=True).unique())
    ts_rank = pd.Series(np.arange(len(unique_ts)), index=unique_ts)
    panel_ranks = pd.to_datetime(panel["timestamp"], utc=True).map(ts_rank).to_numpy()

    prev_test_max = -1
    for train_idx, test_idx in splits:
        assert len(train_idx) > 0 and len(test_idx) > 0
        assert set(train_idx).isdisjoint(set(test_idx))
        train_max_rank = int(panel_ranks[train_idx].max())
        test_min_rank = int(panel_ranks[test_idx].min())
        test_max_rank = int(panel_ranks[test_idx].max())
        assert test_min_rank - train_max_rank >= purge_bars + 1
        if prev_test_max >= 0:
            assert test_min_rank - prev_test_max >= embargo_bars + 1
        prev_test_max = test_max_rank


def test_cross_sectional_rank_ic_direction_and_edge_cases() -> None:
    panel = _make_panel(n_days=20)
    pos = cross_sectional_rank_ic(panel, score_col="score", target_col="fwd_return")
    assert pos["n_periods"] == 20
    assert pos["mean_ic"] > 0.7
    assert pos["ic_ir"] > 1.0

    inv_panel = panel.copy()
    inv_panel["score"] = -inv_panel["score"]
    neg = cross_sectional_rank_ic(inv_panel, score_col="score", target_col="fwd_return")
    assert neg["mean_ic"] < -0.7

    # Constant scores must safely return zeros with no NaNs.
    const_panel = panel.copy()
    const_panel["score"] = 1.0
    zero = cross_sectional_rank_ic(const_panel, score_col="score", target_col="fwd_return")
    assert zero["mean_ic"] == 0.0 and zero["n_periods"] == 0


def test_long_short_bucket_metrics_applies_cost_drag() -> None:
    panel = _make_panel(n_days=40)
    low_cost = long_short_bucket_metrics(panel, top_frac=0.33, fee_bps=0.0, spread_bps=0.0)
    high_cost = long_short_bucket_metrics(panel, top_frac=0.33, fee_bps=25.0, spread_bps=25.0)
    assert low_cost["avg_turnover"] > 0.0
    assert high_cost["net_sharpe"] < low_cost["gross_sharpe"]
    assert high_cost["net_sharpe"] < low_cost["net_sharpe"]


def _tiny_panel(days: list[dict[str, tuple[float, float]]]) -> pd.DataFrame:
    """Build a panel from one {symbol: (score, fwd_return)} mapping per consecutive day."""
    dates = pd.date_range("2025-01-01", periods=len(days), tz="UTC")
    return pd.DataFrame(
        [
            {"timestamp": dt, "symbol": sym, "score": score, "fwd_return": ret}
            for dt, day in zip(dates, days)
            for sym, (score, ret) in day.items()
        ]
    )


@pytest.mark.parametrize("missing", [np.nan, np.inf])
def test_missing_forward_return_does_not_change_selection(missing: float) -> None:
    # A is the top-ranked long. Its unknown return must not promote B (+10%) into the bucket.
    day_ok = {"A": (4.0, 0.02), "B": (3.0, 0.10), "C": (2.0, 0.0), "D": (1.0, 0.01)}
    day_gap = {**day_ok, "A": (4.0, missing)}
    out = long_short_bucket_metrics(
        _tiny_panel([day_ok, day_gap]), top_frac=0.25, fee_bps=100.0, spread_bps=0.0
    )
    # Day 1: +2% long A, -1% short D, 2.0 turnover at 1%. Day 2: A books 0, same weights held.
    assert out["cum_return_net"] == pytest.approx((1 + 0.02 - 0.01 - 0.02) * (1 - 0.01) - 1)
    assert out["avg_turnover"] == pytest.approx(1.0)
    assert out["n_missing_fwd_held"] == 1
    assert out["missing_fwd_gross_weight"] == pytest.approx(1.0)


def test_missing_forward_return_still_pays_turnover() -> None:
    day1 = {"A": (1.0, 0.0), "B": (4.0, 0.0), "C": (3.0, 0.0), "D": (0.0, 0.0)}
    day2 = {"A": (5.0, np.nan), "B": (4.0, 0.0), "C": (3.0, 0.0), "D": (0.0, 0.0)}
    out = long_short_bucket_metrics(
        _tiny_panel([day1, day2]), top_frac=0.25, fee_bps=100.0, spread_bps=0.0
    )
    # Entry trades 2.0; rotating the long from B into the unpriced A trades another 2.0.
    assert out["avg_turnover"] == pytest.approx(2.0)
    assert out["cum_return_net"] == pytest.approx(0.98**2 - 1)


def test_tranche_held_coin_that_loses_its_score_books_real_return() -> None:
    day1 = {"A": (4.0, 0.0), "B": (3.0, 0.0), "C": (2.0, 0.0), "D": (1.0, 0.0)}
    day2 = {"A": (np.nan, -0.40), "B": (3.0, 0.0), "C": (2.0, 0.0), "D": (1.0, 0.0)}
    out = long_short_bucket_metrics(
        _tiny_panel([day1, day2]), top_frac=0.25, fee_bps=0.0, spread_bps=0.0, tranche_days=2
    )
    # Half of day 1's A tranche is still held on day 2 and takes the -40% move.
    assert out["cum_return_net"] == pytest.approx(-0.20)
    assert out["n_missing_fwd_held"] == 0


def test_dates_without_any_forward_return_are_skipped() -> None:
    panel = _make_panel(n_days=20)
    last = panel["timestamp"].max()
    trimmed = panel.loc[panel["timestamp"] < last]
    panel.loc[panel["timestamp"] == last, "fwd_return"] = np.nan
    assert long_short_bucket_metrics(panel) == long_short_bucket_metrics(trimmed)


def test_date_with_a_single_priced_coin_is_not_scored() -> None:
    panel = _make_panel(n_days=20)
    last = panel["timestamp"].max()
    trimmed = panel.loc[panel["timestamp"] < last]
    panel.loc[(panel["timestamp"] == last) & (panel["symbol"] != "AMD"), "fwd_return"] = np.nan
    assert long_short_bucket_metrics(panel) == long_short_bucket_metrics(trimmed)


def test_beta_hedge_counts_held_coin_that_lost_its_score() -> None:
    day1 = {"A": (4.0, 0.0), "BTC-USD": (3.0, 0.0), "C": (2.0, 0.0), "D": (1.0, 0.0)}
    day2 = {"A": (np.nan, 0.0), "BTC-USD": (3.0, 0.10), "C": (2.0, 0.0), "D": (1.0, 0.0)}
    panel = _tiny_panel([day1, day2])
    panel["beta"] = panel["symbol"].map({"A": 1.0, "BTC-USD": 1.0, "C": 0.0, "D": 0.0})
    out = long_short_bucket_metrics(
        panel, top_frac=0.34, fee_bps=0.0, spread_bps=0.0, tranche_days=2,
        beta_col="beta", beta_hedge_symbol="BTC-USD", beta_hedge_cap=2.0,
    )
    # Day 2 holds 0.5 A + 0.5 BTC (beta 1.0), so a -1.0 BTC hedge leaves -0.5 BTC on a +10% day.
    assert out["cum_return_net"] == pytest.approx(-0.05)


def test_deflated_sharpe_ratio_penalizes_multiple_trials() -> None:
    d1 = deflated_sharpe_ratio(sharpe=0.15, n_obs=252, n_trials=1)
    d10 = deflated_sharpe_ratio(sharpe=0.15, n_obs=252, n_trials=10)
    d100 = deflated_sharpe_ratio(sharpe=0.15, n_obs=252, n_trials=100)
    assert 0.0 <= d100 < d10 < d1 <= 1.0
    assert deflated_sharpe_ratio(sharpe=0.5, n_obs=2, n_trials=5) == 0.0


def test_run_worker_sharding_and_merge_shards(tmp_path: Path) -> None:
    spec = get_spec()
    full_configs = spec.default_configs(smoke=False)
    assert len(full_configs) == 4
    assert len(shard_configs(full_configs, 0, 2)) == 2
    assert len(shard_configs(full_configs, 1, 2)) == 2

    export_dir = tmp_path / "dashboard_signals"
    s0 = run_worker(spec, tmp_path, worker_id=0, num_workers=2, smoke=False, export_dashboard_dir=export_dir)
    s1 = run_worker(spec, tmp_path, worker_id=1, num_workers=2, smoke=False)
    assert s0.exists() and s1.exists() and s0 != s1

    merged = merge_shards(tmp_path)
    assert (tmp_path / "leaderboard.csv").exists()
    assert len(merged) == 4
    assert "dsr_multi_trial" in merged.columns
    assert (merged["n_trials_merged"] == 4).all()
    assert (export_dir / "rankings_template_synthetic.json").exists()
    assert (export_dir / "nvda_signals.json").exists()


def test_signal_export_v2_compatibility_and_validation(tmp_path: Path) -> None:
    signals = [
        {
            "date": 1735776000 + i * 86400,
            "price": 100.0 + i,
            "action": 1 if i % 2 == 0 else 0,
            "confidence": 0.75,
            "signal_score": 0.12,
            "rank_pct": 0.85,
            "reason": "walk_forward_oos",
        }
        for i in range(4)
    ]
    research_metrics = {
        "mean_ic": 0.031,
        "ic_ir": 0.62,
        "net_sharpe": 1.24,
        "dsr": 0.96,
        "holdout_start": "2025-07-01",
        "holdout_unlocked": False,
    }

    for sym, market in (("NVDA", "stocks"), ("BTC-USD", "crypto")):
        payload = build_signal_export_v2(
            symbol=sym,
            interval="1d",
            exp_id="test_exp",
            market=market,
            signals=signals,
            research_metrics=research_metrics,
        )
        # v1 required keys
        for key in (
            "symbol",
            "interval",
            "last_updated_utc",
            "model_count",
            "ensemble_metrics",
            "leaderboard_aggregate",
            "signals",
        ):
            assert key in payload
        # v2 additive keys + safe default
        assert payload["schema_version"] == 2
        assert payload["exp_id"] == "test_exp"
        assert payload["market"] == market
        assert payload["production_ready"] is False
        assert payload["research_metrics"] == research_metrics

        written = write_signal_export_v2(payload, tmp_path)
        assert written.name == f"{sym.lower()}_signals.json"
        loaded = json.loads(written.read_text(encoding="utf-8"))
        assert loaded["symbol"] == sym

    rankings_path = write_rankings_export(
        exp_id="test_exp",
        market="crypto",
        as_of_utc="2025-06-30T00:00:00Z",
        rankings_rows=[{"symbol": "BTC-USD", "score": 0.5, "rank_pct": 1.0, "close": 100000.0}],
        out_dir=tmp_path,
    )
    assert rankings_path.exists()

    with pytest.raises(ValueError, match="Invalid dashboard symbol"):
        build_signal_export_v2(
            symbol="../bad!",
            interval="1d",
            exp_id="test_exp",
            market="stocks",
            signals=signals,
            research_metrics=research_metrics,
        )

    with pytest.raises(ValueError, match="market must be one of"):
        ExperimentConfig(exp_id="bad", market="forex", holdout_start="2025-01-01")


def test_holdout_rolling_warmup_and_no_fit_leakage() -> None:
    """unlock_holdout=True must warm rolling features from dev_df without fitting on holdout."""
    from src.research.runner import evaluate_config

    seen_train_max_ts: list[pd.Timestamp] = []

    class RollingCheckSpec:
        exp_id = "warmup_check"
        market = "crypto"

        def default_configs(self, smoke: bool = False) -> list[ExperimentConfig]:
            return [
                ExperimentConfig(
                    exp_id=self.exp_id,
                    market=self.market,
                    holdout_start="2025-03-01",
                    purge_bars=2,
                    embargo_bars=2,
                    n_splits=2,
                    rebalance_step=3,
                    top_frac=0.33,
                )
            ]

        def load_panel(self, config: ExperimentConfig, smoke: bool = False) -> pd.DataFrame:
            return _make_panel(n_days=70)

        def compute_features(self, panel: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
            ordered = panel.sort_values(["symbol", "timestamp"])
            roll = ordered.groupby("symbol", sort=False)["close"].transform(
                lambda s: s.rolling(10, min_periods=10).mean()
            )
            return pd.DataFrame({"ts": ordered["timestamp"], "roll10": roll}).reindex(panel.index)

        def fit_predict(
            self,
            train_X: pd.DataFrame,
            train_y: pd.Series,
            test_X: pd.DataFrame,
            config: ExperimentConfig,
        ) -> pd.Series:
            seen_train_max_ts.append(pd.to_datetime(train_X["ts"], utc=True).max())
            # Output roll10 validity flag as score: NaN if cold-start failed.
            return test_X["roll10"].copy()

    spec = RollingCheckSpec()
    cfg = spec.default_configs()[0]
    row, scored = evaluate_config(spec, cfg, unlock_holdout=True)

    # First holdout rows must have valid (non-NaN) 10-day rolling mean warmed from dev_df.
    hold_rows = scored.loc[scored["is_holdout"]]
    assert not hold_rows.empty
    assert hold_rows["score"].notna().all()

    # fit_predict must never see any timestamp >= holdout_start.
    cutoff = pd.Timestamp(cfg.holdout_start, tz="UTC")
    assert all(ts < cutoff for ts in seen_train_max_ts)

    # Non-overlapping rebalance_step=3 scales periods_per_year accordingly.
    assert row["rebalance_step"] == 3
    assert row["periods_per_year"] == pytest.approx(365.0 / 3.0)


def test_enforce_holdout_vault_boundary_purge_and_straddler() -> None:
    panel = _make_panel(n_days=20, symbols=["A", "B", "GAP"])
    dates = np.sort(panel["timestamp"].unique())
    cutoff = pd.Timestamp(dates[15]).strftime("%Y-%m-%d")
    panel["realized_return"] = panel["fwd_return"]
    panel["fwd_funding_1d"] = 0.0003
    # Remove GAP's last dev bar (dates[14]) so dates[13] is GAP's trailing dev row before holdout.
    panel = panel.loc[~((panel["symbol"] == "GAP") & (panel["timestamp"] == dates[14]))].reset_index(drop=True)

    # Default label_horizon_bars=0 stays unpurged (preserves diagnostic callers like cross_venue_check.py).
    raw_dev, _ = enforce_holdout_vault(panel, cutoff)
    assert raw_dev["fwd_return"].notna().all()

    purged_dev, purged_hold = enforce_holdout_vault(
        panel, cutoff, unlock_holdout=True, label_horizon_bars=1
    )
    assert len(purged_dev) + len(purged_hold) == len(panel)
    for col in ("fwd_return", "realized_return", "fwd_funding_1d"):
        # Trailing global dev timestamp (dates[14]) is nulled for A & B.
        assert purged_dev.loc[purged_dev["timestamp"] == dates[14], col].isna().all()
        # GAP's archive-gap straddling row (dates[13]) is also nulled because GAP appears in holdout.
        assert purged_dev.loc[(purged_dev["symbol"] == "GAP") & (purged_dev["timestamp"] == dates[13]), col].isna().all()
        # Non-straddling symbols on dates[13] remain intact.
        assert purged_dev.loc[(purged_dev["symbol"] != "GAP") & (purged_dev["timestamp"] == dates[13]), col].notna().all()


@pytest.mark.parametrize("horizon", [1, 21])
def test_evaluate_config_holdout_corruption_does_not_leak_to_dev(horizon: int) -> None:
    from src.research.runner import evaluate_config

    n_days = 140
    base_panel = _make_panel(n_days=n_days)
    dates = np.sort(base_panel["timestamp"].unique())
    cutoff_idx = 110
    cutoff = pd.Timestamp(dates[cutoff_idx]).strftime("%Y-%m-%d")

    def _recompute_labels(df: pd.DataFrame) -> pd.DataFrame:
        out = df.sort_values(["symbol", "timestamp"]).reset_index(drop=True)
        fut = out.groupby("symbol", sort=False)["close"].shift(-horizon)
        out["fwd_return"] = (fut / out["close"]) - 1.0
        out["realized_return"] = out["fwd_return"]
        return out

    clean = _recompute_labels(base_panel)
    corrupted = base_panel.copy()
    corrupted.loc[corrupted["timestamp"] >= pd.Timestamp(cutoff, tz="UTC"), "close"] *= 1000.0
    corrupted = _recompute_labels(corrupted)

    class BoundarySpec:
        exp_id = f"boundary_h{horizon}"
        market = "stocks"

        def __init__(self, df: pd.DataFrame) -> None:
            self._df = df

        def default_configs(self, smoke: bool = False) -> list[ExperimentConfig]:
            return [
                ExperimentConfig(
                    exp_id=self.exp_id,
                    market=self.market,
                    holdout_start=cutoff,
                    purge_bars=max(2, horizon),
                    embargo_bars=2,
                    n_splits=2,
                    rebalance_step=horizon,
                    top_frac=0.33,
                )
            ]

        def load_panel(self, config: ExperimentConfig, smoke: bool = False) -> pd.DataFrame:
            return self._df.copy()

        def compute_features(self, panel: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
            ordered = panel.sort_values(["symbol", "timestamp"])
            roll = ordered.groupby("symbol", sort=False)["close"].transform(
                lambda s: s.rolling(5, min_periods=5).mean()
            )
            return pd.DataFrame({"score": ordered["score"], "roll5": roll}).reindex(panel.index)

        def fit_predict(
            self,
            train_X: pd.DataFrame,
            train_y: pd.Series,
            test_X: pd.DataFrame,
            config: ExperimentConfig,
        ) -> pd.Series:
            return test_X["score"].copy()

    cfg = BoundarySpec(clean).default_configs()[0]
    row_a, scored_a = evaluate_config(BoundarySpec(clean), cfg, unlock_holdout=False)
    row_b, scored_b = evaluate_config(BoundarySpec(corrupted), cfg, unlock_holdout=False)
    assert row_a == row_b
    pd.testing.assert_frame_equal(scored_a, scored_b)

    # Holdout rolling warm-up at the first holdout bar stays non-NaN when unlocked.
    assert cfg.resolved_label_horizon_bars == horizon
    row_u, scored_u = evaluate_config(BoundarySpec(clean), cfg, unlock_holdout=True)
    assert row_u["holdout_n_periods"] >= 0
    assert scored_u.loc[scored_u["is_holdout"], "score"].notna().all()


def test_render_leaderboard_rich_output() -> None:
    from rich.console import Console

    from src.research.display import render_leaderboard

    df_locked = pd.DataFrame(
        [
            {
                "exp_id": "crypto_carry_v2",
                "market": "crypto",
                "interval": "1d",
                "rebalance_step": 1,
                "tranche_days": 3,
                "inverse_vol_col": "raw_vol_20d",
                "long_block_col": "long_distress_blocked",
                "target_vol_ann": 0.15,
                "holdout_start": "2025-11-01",
                "holdout_unlocked": False,
                "fee_bps": 5.0,
                "spread_bps": 5.0,
                "params_json": json.dumps({"name": "carry_taker_t3_vt15"}),
                "mean_ic": 0.0245,
                "ic_ir": 0.139,
                "gross_sharpe": 2.05,
                "net_sharpe": 1.541,
                "avg_turnover": 0.278,
                "max_drawdown": -0.211,
                "cum_return_net": 2.884,
                "n_trials_merged": 6,
                "dsr_multi_trial": 0.9817,
            }
        ]
    )
    con = Console(record=True, width=150, force_terminal=False)
    out = render_leaderboard(df_locked, console=con)
    assert "LOCKED >= 2025-11-01" in out
    assert "carry_taker_t3_vt15" in out
    assert "3/3 PASS" in out

    df_unlocked = df_locked.copy()
    df_unlocked["holdout_unlocked"] = True
    df_unlocked["holdout_mean_ic"] = 0.031
    df_unlocked["holdout_ic_ir"] = 0.18
    df_unlocked["holdout_net_sharpe"] = 1.42
    df_unlocked["holdout_n_periods"] = 390
    con2 = Console(record=True, width=150, force_terminal=False)
    out2 = render_leaderboard(df_unlocked, console=con2)
    assert "UNLOCKED >= 2025-11-01" in out2
    assert "Holdout Vault Results" in out2


