"""Tests for the isolated research harness (src/research/) and v2 signal contract."""

from __future__ import annotations

import dataclasses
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
from src.research.runner import evaluate_config, merge_shards, run_worker, shard_configs
from src.research.validation import (
    cross_sectional_rank_ic,
    deflated_sharpe_ratio,
    enforce_holdout_vault,
    long_short_bucket_metrics,
    newey_west_t,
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


def test_long_short_bucket_metrics_return_weights_and_live_bar() -> None:
    panel = _make_panel(n_days=40)
    base = long_short_bucket_metrics(panel, top_frac=0.33, fee_bps=5.0, spread_bps=5.0)
    metrics, weights_df = long_short_bucket_metrics(
        panel,
        top_frac=0.33,
        fee_bps=5.0,
        spread_bps=5.0,
        return_weights=True,
    )
    assert metrics == base
    assert not weights_df.empty
    assert set(["timestamp", "symbol", "target_weight", "btc_hedge_weight", "vol_scale", "port_net_ret"]).issubset(
        weights_df.columns
    )

    # Verify per-period realized net returns reproduce cum_return_net exactly.
    port_rets = (
        weights_df.drop_duplicates(subset=["timestamp"], keep="last")
        .sort_values("timestamp")["port_net_ret"]
        .to_numpy(dtype=np.float64)
    )
    reproduced_cum = float(np.prod(1.0 + np.clip(port_rets, -0.999, None)) - 1.0)
    assert reproduced_cum == pytest.approx(base["cum_return_net"], abs=1e-12)

    # Reconstruct gross/turnover from emitted target weights to verify exact accounting.
    cost_rate = (5.0 + 5.0) / 10_000.0
    ret_lookup = panel.set_index(["timestamp", "symbol"])["fwd_return"].to_dict()
    prev_w: dict[str, float] = {}
    rebuilt_nets: list[float] = []
    for ts, grp in weights_df.groupby("timestamp", sort=True):
        cur_w = dict(zip(grp["symbol"].astype(str), grp["target_weight"].astype(float)))
        syms = set(prev_w) | set(cur_w)
        turnover = sum(abs(cur_w.get(s, 0.0) - prev_w.get(s, 0.0)) for s in syms)
        gross = sum(w * float(ret_lookup[(ts, s)]) for s, w in cur_w.items() if abs(w) > 0.0)
        rebuilt_nets.append(gross - turnover * cost_rate)
        prev_w = cur_w
    np.testing.assert_allclose(rebuilt_nets, port_rets, atol=1e-12)

    # Appending a final live bar with NaN fwd_return must emit weights without altering stats.
    last_ts = panel["timestamp"].max()
    live_bar = panel.loc[panel["timestamp"] == last_ts].copy()
    live_bar["timestamp"] = last_ts + pd.Timedelta(days=1)
    live_bar["fwd_return"] = np.nan
    with_live = pd.concat([panel, live_bar], ignore_index=True)

    live_metrics, live_weights = long_short_bucket_metrics(
        with_live,
        top_frac=0.33,
        fee_bps=5.0,
        spread_bps=5.0,
        return_weights=True,
        include_live_bar=True,
    )
    assert live_metrics == base
    live_ts = live_bar["timestamp"].iloc[0]
    live_rows = live_weights.loc[live_weights["timestamp"] == live_ts]
    assert not live_rows.empty
    assert live_rows["port_net_ret"].isna().all()
    assert (live_rows["target_weight"] > 0).any()
    assert (live_rows["target_weight"] < 0).any()


def test_simulate_equity_summary_supports_shorts_mark_to_market() -> None:
    from src.research.contract import _simulate_equity_summary

    # Short at 100, drop to 80, close -> +20% on 80% notional = +16% return.
    short_win = [
        {"price": 100.0, "action": -1},
        {"price": 90.0, "action": -1},
        {"price": 80.0, "action": 0},
    ]
    res = _simulate_equity_summary(short_win, initial_balance=1000.0)
    assert res["simulated_return_pct"] == pytest.approx(16.0, abs=0.01)
    assert res["simulated_final_balance"] == pytest.approx(1160.0, abs=0.01)
    assert res["simulated_trade_count"] == 2
    assert res["simulated_max_dd_pct"] == pytest.approx(0.0, abs=0.01)

    # Flat prices on long entry/exit must never inflate equity.
    flat = [
        {"price": 100.0, "action": 1},
        {"price": 100.0, "action": 1},
        {"price": 100.0, "action": 0},
    ]
    res_flat = _simulate_equity_summary(flat, initial_balance=1000.0)
    assert res_flat["simulated_return_pct"] == pytest.approx(0.0, abs=0.01)
    assert res_flat["simulated_final_balance"] == pytest.approx(1000.0, abs=0.01)


def test_select_export_candidate_prefers_gate_passing_over_dd_breach() -> None:
    from src.research.runner import _select_export_candidate

    cfg_bad_dd = ExperimentConfig(exp_id="e", market="crypto", holdout_start="2025-11-01", params={"name": "high_sr_bad_dd"})
    cfg_good = ExperimentConfig(exp_id="e", market="crypto", holdout_start="2025-11-01", params={"name": "gate_passing"})
    empty_df = pd.DataFrame()
    candidates = [
        (cfg_bad_dd, {"net_sharpe": 1.80, "max_drawdown": -0.40}, empty_df),
        (cfg_good, {"net_sharpe": 1.69, "max_drawdown": -0.22}, empty_df),
    ]
    chosen_cfg, _, _ = _select_export_candidate(candidates)
    assert chosen_cfg.params["name"] == "gate_passing"

    explicit_cfg, _, _ = _select_export_candidate(candidates, explicit_trial="high_sr_bad_dd")
    assert explicit_cfg.params["name"] == "high_sr_bad_dd"

    with pytest.raises(ValueError, match="not found in assigned shard"):
        _select_export_candidate(candidates, explicit_trial="missing_trial")


def test_export_panel_blocks_holdout_leak_and_writes_3state_actions(tmp_path: Path) -> None:
    from src.research.runner import _export_panel_to_dashboard

    panel = _make_panel(n_days=40)
    cutoff = pd.Timestamp(panel["timestamp"].sort_values().unique()[30]).strftime("%Y-%m-%d")
    panel["is_holdout"] = panel["timestamp"] >= pd.Timestamp(cutoff, tz="UTC")
    cfg = ExperimentConfig(
        exp_id="export_guard_test",
        market="crypto",
        holdout_start=cutoff,
        top_frac=0.33,
        params={"name": "test_trial"},
    )
    metrics_row = {
        "exp_id": cfg.exp_id,
        "market": cfg.market,
        "interval": "1d",
        "holdout_start": cutoff,
        "holdout_unlocked": False,
        "mean_ic": 0.05,
        "ic_ir": 0.4,
        "gross_sharpe": 1.8,
        "net_sharpe": 1.6,
        "max_drawdown": -0.15,
        "cum_return_net": 0.42,
        "avg_turnover": 0.25,
        "dsr_single_trial": 0.97,
        "n_periods": 30,
        "periods_per_year": 365.0,
        "params_json": json.dumps({"name": "test_trial"}),
    }

    _export_panel_to_dashboard(
        scored_panel=panel,
        metrics_row=metrics_row,
        config=cfg,
        out_dir=tmp_path,
    )

    rankings = json.loads((tmp_path / "rankings_export_guard_test.json").read_text(encoding="utf-8"))
    assert rankings["schema_version"] == 2
    assert rankings["production_ready"] is False
    assert rankings["trial_name"] == "test_trial"
    assert pd.Timestamp(rankings["as_of_utc"]) < pd.Timestamp(cutoff, tz="UTC")
    sides = {r["side"] for r in rankings["rankings"]}
    assert "LONG" in sides and "SHORT" in sides
    assert rankings["research_metrics"]["max_drawdown"] == pytest.approx(-0.15)
    assert rankings["research_metrics"]["cum_return_net"] == pytest.approx(0.42)

    actions_seen: set[int] = set()
    for p in tmp_path.glob("*_signals.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        for sig in data["signals"]:
            actions_seen.add(int(sig["action"]))
            assert pd.Timestamp(sig["date"], unit="s", tz="UTC") < pd.Timestamp(cutoff, tz="UTC")
    assert {-1, 1}.issubset(actions_seen)


def test_build_signal_export_v2_allows_null_and_rejects_nan(tmp_path: Path) -> None:
    def _reject_const(token: str) -> None:
        raise AssertionError(f"Invalid JSON constant emitted: {token}")

    signals = [
        {
            "date": 1735776000,
            "price": 100.0,
            "action": 1,
            "target_weight": 0.05,
            "confidence": None,
            "signal_score": None,
            "rank_pct": None,
            "reason": "tranche_rolloff_ineligible",
        }
    ]
    payload = build_signal_export_v2(
        symbol="ATOM-USD",
        interval="1d",
        exp_id="null_check",
        market="crypto",
        signals=signals,
        research_metrics={"net_sharpe": None, "mean_ic": None, "dsr": None},
    )
    assert payload["leaderboard_aggregate"]["avg_sharpe"] is None
    assert payload["leaderboard_aggregate"]["max_sharpe"] is None
    assert payload["signals"][0]["signal_score"] is None
    assert payload["signals"][0]["confidence"] is None
    assert payload["signals"][0]["rank_pct"] is None

    written = write_signal_export_v2(payload, tmp_path)
    loaded = json.loads(written.read_text(encoding="utf-8"), parse_constant=_reject_const)
    assert loaded["leaderboard_aggregate"]["avg_sharpe"] is None
    assert loaded["signals"][0]["signal_score"] is None

    with pytest.raises(ValueError, match="Non-finite float"):
        build_signal_export_v2(
            symbol="ATOM-USD",
            interval="1d",
            exp_id="nan_check",
            market="crypto",
            signals=[{**signals[0], "signal_score": float("nan")}],
            research_metrics={"net_sharpe": None},
        )
    with pytest.raises(ValueError, match="Non-finite float"):
        build_signal_export_v2(
            symbol="ATOM-USD",
            interval="1d",
            exp_id="nan_sharpe_check",
            market="crypto",
            signals=signals,
            research_metrics={"net_sharpe": float("nan")},
        )


def test_export_panel_emits_weights_when_last_dev_bar_labels_are_nan(tmp_path: Path) -> None:
    """PR #12 blanks trailing dev labels; export must still emit nonzero weights without changing metrics."""
    from src.research.runner import _export_panel_to_dashboard

    def _reject_const(token: str) -> None:
        raise AssertionError(f"Invalid JSON constant emitted: {token}")

    panel = _make_panel(n_days=40)
    dates = np.sort(panel["timestamp"].unique())
    cutoff = pd.Timestamp(dates[30]).strftime("%Y-%m-%d")
    last_dev_ts = pd.Timestamp(dates[29])
    panel["is_holdout"] = panel["timestamp"] >= pd.Timestamp(cutoff, tz="UTC")
    panel["realized_return"] = panel["fwd_return"]
    dev_clean = panel.loc[~panel["is_holdout"] & (panel["timestamp"] < last_dev_ts)].copy()
    panel_purged = panel.copy()
    panel_purged.loc[panel_purged["timestamp"] == last_dev_ts, ["fwd_return", "realized_return"]] = np.nan

    # Backtest metrics (include_live_bar=False) must be identical with or without the purged trailing bar.
    dev_purged = panel_purged.loc[~panel_purged["is_holdout"]]
    m_clean = long_short_bucket_metrics(dev_clean, target_col="realized_return", top_frac=0.33)
    m_purged = long_short_bucket_metrics(dev_purged, target_col="realized_return", top_frac=0.33)
    assert m_purged == m_clean
    assert m_purged["n_periods"] == 29

    cfg = ExperimentConfig(
        exp_id="purged_export_test",
        market="crypto",
        holdout_start=cutoff,
        top_frac=0.33,
        params={"name": "test_trial"},
    )
    metrics_row = {
        "exp_id": cfg.exp_id,
        "market": cfg.market,
        "interval": "1d",
        "holdout_start": cutoff,
        "holdout_unlocked": False,
        "mean_ic": 0.05,
        "ic_ir": 0.4,
        "gross_sharpe": m_purged["gross_sharpe"],
        "net_sharpe": m_purged["net_sharpe"],
        "max_drawdown": m_purged["max_drawdown"],
        "cum_return_net": m_purged["cum_return_net"],
        "avg_turnover": m_purged["avg_turnover"],
        "dsr_single_trial": 0.97,
        "n_periods": m_purged["n_periods"],
        "periods_per_year": 365.0,
        "params_json": json.dumps({"name": "test_trial"}),
    }

    _export_panel_to_dashboard(
        scored_panel=panel_purged,
        metrics_row=metrics_row,
        config=cfg,
        out_dir=tmp_path,
    )

    rankings = json.loads(
        (tmp_path / "rankings_purged_export_test.json").read_text(encoding="utf-8"),
        parse_constant=_reject_const,
    )
    assert pd.Timestamp(rankings["as_of_utc"]) == last_dev_ts
    assert rankings["gross_leverage"] > 0.0
    active_rows = [r for r in rankings["rankings"] if r["action"] != 0]
    assert any(r["side"] == "LONG" and r["target_weight"] > 0 for r in active_rows)
    assert any(r["side"] == "SHORT" and r["target_weight"] < 0 for r in active_rows)

    for r in active_rows:
        sig_data = json.loads(
            (tmp_path / f"{r['symbol'].lower()}_signals.json").read_text(encoding="utf-8"),
            parse_constant=_reject_const,
        )
        last_bar = sig_data["signals"][-1]
        assert pd.Timestamp(last_bar["date"], unit="s", tz="UTC") == last_dev_ts
        assert last_bar["action"] == r["action"]
        assert last_bar["target_weight"] == pytest.approx(r["target_weight"])


def test_vol_target_lag_ignores_the_latest_returns_by_hand() -> None:
    # One long (A) and one short (B): the unscaled return each day is exactly A's return.
    rets = [0.10, -0.10, 0.001, -0.001, 0.05]
    dates = pd.date_range("2025-01-01", periods=len(rets), freq="D", tz="UTC")
    panel = pd.DataFrame(
        [
            {"timestamp": d, "symbol": s, "score": score, "fwd_return": r if s == "A" else 0.0}
            for d, r in zip(dates, rets)
            for s, score in (("A", 1.0), ("B", -1.0))
        ]
    )
    kwargs = dict(
        top_frac=0.5, fee_bps=0.0, spread_bps=0.0, periods_per_year=365.0,
        target_vol_ann=0.15, vol_target_window=2,
    )
    daily = 0.15 / 365.0**0.5

    def expected(lag: int) -> float:
        equity = 1.0
        for t, r in enumerate(rets):
            known = rets[: max(t - lag, 0)]
            scale = min(1.0, daily / np.std(known[-2:], ddof=1)) if len(known) >= 2 else 1.0
            equity *= 1.0 + r * scale
        return equity - 1.0

    for lag in (0, 1, 2):
        out = long_short_bucket_metrics(panel, vol_target_lag=lag, **kwargs)
        assert out["cum_return_net"] == pytest.approx(expected(lag))
    assert expected(0) != pytest.approx(expected(1))
    assert long_short_bucket_metrics(panel, **kwargs) == long_short_bucket_metrics(
        panel, vol_target_lag=0, **kwargs
    )
    with pytest.raises(ValueError, match="vol_target_lag"):
        long_short_bucket_metrics(panel, vol_target_lag=-1, **kwargs)


def test_new_config_fields_default_to_the_old_behaviour() -> None:
    spec = get_spec()
    cfg = spec.default_configs()[0]
    assert (cfg.min_train_periods, cfg.vol_target_lag) == (None, 0)

    row, scored = evaluate_config(spec, cfg)
    explicit, explicit_scored = evaluate_config(
        spec, dataclasses.replace(cfg, min_train_periods=30, vol_target_lag=0)
    )
    assert row == pytest.approx(explicit, nan_ok=True)
    pd.testing.assert_frame_equal(scored, explicit_scored)
    later, later_scored = evaluate_config(spec, dataclasses.replace(cfg, min_train_periods=40))
    assert later["min_train_periods"] == 40
    assert len(later_scored) < len(scored)

    with pytest.raises(ValueError, match="min_train_periods"):
        dataclasses.replace(cfg, min_train_periods=0)
    with pytest.raises(ValueError, match="vol_target_lag"):
        dataclasses.replace(cfg, vol_target_lag=-1)


def test_newey_west_t_matches_the_plain_t_at_zero_lags() -> None:
    x = pd.Series([0.01, 0.03, -0.02, 0.04, 0.02])
    plain = x.mean() / (x.std(ddof=0) / len(x) ** 0.5)
    assert newey_west_t(x, lags=0) == pytest.approx(plain)
    assert np.isnan(newey_west_t(x.iloc[:1]))
