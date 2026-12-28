"""Sharded experiment runner and atomic leaderboard merger."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.research.contract import (
    REALIZED_RETURN_COL,
    REQUIRED_PANEL_COLS,
    ExperimentConfig,
    ExperimentSpec,
    build_signal_export_v2,
    write_rankings_export,
    write_signal_export_v2,
)
from src.research.validation import (
    cross_sectional_rank_ic,
    deflated_sharpe_ratio,
    enforce_holdout_vault,
    long_short_bucket_metrics,
    purged_walk_forward_splits,
)


def shard_configs(
    configs: list[ExperimentConfig],
    worker_id: int,
    num_workers: int,
) -> list[ExperimentConfig]:
    """Deterministically assign configs across workers via round-robin slicing."""
    if num_workers < 1:
        raise ValueError(f"num_workers must be >= 1, got {num_workers}")
    if not (0 <= worker_id < num_workers):
        raise ValueError(f"worker_id must be in [0, {num_workers}), got {worker_id}")
    return configs[worker_id::num_workers]


def _validate_panel(panel: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_PANEL_COLS if c not in panel.columns]
    if missing:
        raise ValueError(f"Panel is missing required columns: {missing}")
    out = panel.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    out = out.sort_values(["timestamp", "symbol"], kind="mergesort").reset_index(drop=True)
    return out


def _periods_per_year(interval: str, market: str, rebalance_step: int = 1) -> float:
    base_days = 365.0 if market == "crypto" else 252.0
    if interval == "1d":
        return base_days / max(int(rebalance_step), 1)
    if interval == "4h":
        return (base_days * (6.0 if market == "crypto" else 1.625)) / max(int(rebalance_step), 1)
    if interval == "1h":
        return (base_days * (24.0 if market == "crypto" else 6.5)) / max(int(rebalance_step), 1)
    return base_days / max(int(rebalance_step), 1)


def _subsample_rebalance_dates(scored_panel: pd.DataFrame, step: int) -> pd.DataFrame:
    """Subsample to non-overlapping rebalance timestamps for multi-day forward horizons."""
    if step <= 1 or scored_panel.empty:
        return scored_panel
    unique_ts = np.sort(pd.to_datetime(scored_panel["timestamp"], utc=True).unique())
    keep = set(unique_ts[::step])
    mask = pd.to_datetime(scored_panel["timestamp"], utc=True).isin(keep)
    return scored_panel.loc[mask].copy()


def evaluate_config(
    spec: ExperimentSpec,
    config: ExperimentConfig,
    *,
    smoke: bool = False,
    unlock_holdout: bool = False,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate one ExperimentConfig with strict holdout gating and purged WF splits."""
    panel = _validate_panel(spec.load_panel(config, smoke=smoke))
    dev_df, holdout_df = enforce_holdout_vault(
        panel,
        config.holdout_start,
        unlock_holdout=unlock_holdout,
        label_horizon_bars=config.resolved_label_horizon_bars,
    )
    if dev_df.empty:
        raise ValueError(f"No dev rows prior to holdout_start={config.holdout_start}")

    dev_df = dev_df.reset_index(drop=True)
    dev_X = spec.compute_features(dev_df, config)
    dev_y = dev_df["fwd_return"].astype(float)

    min_train = 15 if smoke else 30
    splits = purged_walk_forward_splits(
        dev_df["timestamp"],
        n_splits=config.n_splits,
        purge_bars=config.purge_bars,
        embargo_bars=config.embargo_bars,
        min_train_periods=min_train,
    )

    pnl_col = REALIZED_RETURN_COL if REALIZED_RETURN_COL in dev_df.columns else "fwd_return"
    extra_cols = [
        c
        for c in (pnl_col, config.inverse_vol_col, config.long_block_col, config.beta_col)
        if c and c in dev_df.columns
    ]
    keep_cols = list(dict.fromkeys(["timestamp", "symbol", "close", "fwd_return", *extra_cols]))

    oos_frames: list[pd.DataFrame] = []
    for train_idx, test_idx in splits:
        preds = spec.fit_predict(
            dev_X.iloc[train_idx],
            dev_y.iloc[train_idx],
            dev_X.iloc[test_idx],
            config,
        )
        fold_df = dev_df.iloc[test_idx][keep_cols].copy()
        fold_df["score"] = preds.reindex(dev_X.iloc[test_idx].index).to_numpy(dtype=np.float64)
        fold_df["is_holdout"] = False
        oos_frames.append(fold_df)

    scored_panel = pd.concat(oos_frames, axis=0, ignore_index=True)

    # Optional single-shot holdout evaluation (only when explicitly unlocked).
    # Compute causal features on dev + holdout concatenated so rolling windows at the
    # start of holdout are properly warmed up; fit_predict still sees ONLY dev rows
    # strictly older than the final purge_bars timestamps.
    holdout_metrics: dict[str, Any] = {}
    ppy = _periods_per_year(config.interval, config.market, config.rebalance_step)
    if unlock_holdout and not holdout_df.empty:
        holdout_df = holdout_df.reset_index(drop=True)
        unique_dev_ts = np.sort(dev_df["timestamp"].unique())
        purge_gap = max(config.purge_bars, config.resolved_label_horizon_bars)
        cutoff_rank = max(len(unique_dev_ts) - purge_gap, 1)
        allowed_ts = set(unique_dev_ts[:cutoff_rank])
        fit_mask = dev_df["timestamp"].isin(allowed_ts)
        full_df = pd.concat([dev_df, holdout_df], axis=0, ignore_index=True)
        full_X = spec.compute_features(full_df, config)
        hold_X = full_X.iloc[len(dev_df):].reset_index(drop=True)
        preds_h = spec.fit_predict(
            dev_X.loc[fit_mask],
            dev_y.loc[fit_mask],
            hold_X,
            config,
        )
        h_extra_cols = [
            c
            for c in (pnl_col, config.inverse_vol_col, config.long_block_col, config.beta_col)
            if c and c in holdout_df.columns
        ]
        h_keep_cols = list(dict.fromkeys(["timestamp", "symbol", "close", "fwd_return", *h_extra_cols]))
        h_scored = holdout_df[h_keep_cols].copy()
        h_scored["score"] = preds_h.reindex(hold_X.index).to_numpy(dtype=np.float64)
        h_scored["is_holdout"] = True
        h_ic = cross_sectional_rank_ic(h_scored)
        h_ls = long_short_bucket_metrics(
            _subsample_rebalance_dates(h_scored, config.rebalance_step),
            target_col=pnl_col,
            top_frac=config.top_frac,
            fee_bps=config.fee_bps,
            spread_bps=config.spread_bps,
            long_only=config.long_only,
            periods_per_year=ppy,
            vol_col=config.inverse_vol_col,
            long_block_col=config.long_block_col,
            tranche_days=config.tranche_days,
            target_vol_ann=config.target_vol_ann,
            beta_col=config.beta_col,
            beta_hedge_symbol=config.beta_hedge_symbol,
            beta_hedge_cap=config.beta_hedge_cap,
        )
        holdout_metrics = {
            "holdout_mean_ic": h_ic["mean_ic"],
            "holdout_ic_ir": h_ic["ic_ir"],
            "holdout_net_sharpe": h_ls["net_sharpe"],
            "holdout_n_periods": h_ls["n_periods"],
        }
        scored_panel = pd.concat([scored_panel, h_scored], axis=0, ignore_index=True)

    cv_panel = scored_panel.loc[~scored_panel["is_holdout"]]
    ic = cross_sectional_rank_ic(cv_panel)
    ls = long_short_bucket_metrics(
        _subsample_rebalance_dates(cv_panel, config.rebalance_step),
        target_col=pnl_col,
        top_frac=config.top_frac,
        fee_bps=config.fee_bps,
        spread_bps=config.spread_bps,
        long_only=config.long_only,
        periods_per_year=ppy,
        vol_col=config.inverse_vol_col,
        long_block_col=config.long_block_col,
        tranche_days=config.tranche_days,
        target_vol_ann=config.target_vol_ann,
        beta_col=config.beta_col,
        beta_hedge_symbol=config.beta_hedge_symbol,
        beta_hedge_cap=config.beta_hedge_cap,
    )
    # Feed per-period (non-annualized) Sharpe to DSR alongside period count.
    sr_per_period = ls["net_sharpe"] / (ppy ** 0.5) if ppy > 0 else 0.0
    dsr_single = deflated_sharpe_ratio(
        sharpe=sr_per_period,
        n_obs=ls["n_periods"],
        n_trials=1,
        skew=ls["skew"],
        kurtosis=ls["kurtosis"],
    )

    row: dict[str, Any] = {
        "exp_id": config.exp_id,
        "market": config.market,
        "interval": config.interval,
        "rebalance_step": config.rebalance_step,
        "tranche_days": config.tranche_days,
        "inverse_vol_col": config.inverse_vol_col or "",
        "long_block_col": config.long_block_col or "",
        "target_vol_ann": config.target_vol_ann if config.target_vol_ann is not None else np.nan,
        "beta_col": config.beta_col or "",
        "beta_hedge_symbol": config.beta_hedge_symbol or "",
        "holdout_start": config.holdout_start,
        "holdout_unlocked": bool(unlock_holdout),
        "purge_bars": config.purge_bars,
        "embargo_bars": config.embargo_bars,
        "n_splits": config.n_splits,
        "top_frac": config.top_frac,
        "fee_bps": config.fee_bps,
        "spread_bps": config.spread_bps,
        "long_only": config.long_only,
        "params_json": json.dumps(config.params, sort_keys=True),
        "mean_ic": ic["mean_ic"],
        "ic_std": ic["ic_std"],
        "ic_ir": ic["ic_ir"],
        "hit_rate_pos_ic": ic["hit_rate_pos_ic"],
        "gross_sharpe": ls["gross_sharpe"],
        "net_sharpe": ls["net_sharpe"],
        "avg_turnover": ls["avg_turnover"],
        "max_drawdown": ls["max_drawdown"],
        "cum_return_net": ls["cum_return_net"],
        "skew": ls["skew"],
        "kurtosis": ls["kurtosis"],
        "n_periods": ls["n_periods"],
        "n_missing_fwd_held": ls["n_missing_fwd_held"],
        "missing_fwd_gross_weight": ls["missing_fwd_gross_weight"],
        "periods_per_year": ppy,
        "dsr_single_trial": dsr_single,
        **holdout_metrics,
    }
    return row, scored_panel


def _export_panel_to_dashboard(
    *,
    scored_panel: pd.DataFrame,
    metrics_row: dict[str, Any],
    out_dir: Path,
    top_frac: float,
) -> None:
    if scored_panel.empty:
        return

    ranked = scored_panel.copy()
    ranked["rank_pct"] = ranked.groupby("timestamp")["score"].rank(pct=True)
    long_cutoff = 1.0 - top_frac

    research_metrics = {
        "mean_ic": round(float(metrics_row["mean_ic"]), 6),
        "ic_ir": round(float(metrics_row["ic_ir"]), 4),
        "net_sharpe": round(float(metrics_row["net_sharpe"]), 4),
        "dsr": round(float(metrics_row["dsr_single_trial"]), 4),
        "holdout_start": metrics_row["holdout_start"],
        "holdout_unlocked": bool(metrics_row["holdout_unlocked"]),
    }

    for sym, grp in ranked.groupby("symbol", sort=True):
        grp_sorted = grp.sort_values("timestamp")
        sigs = []
        for rec in grp_sorted.itertuples(index=False):
            ts_unix = int(pd.Timestamp(rec.timestamp).timestamp())
            rank_pct = float(rec.rank_pct) if np.isfinite(rec.rank_pct) else 0.5
            score = float(rec.score) if np.isfinite(rec.score) else 0.0
            action = 1 if rank_pct >= long_cutoff else 0
            sigs.append(
                {
                    "date": ts_unix,
                    "price": float(rec.close),
                    "action": action,
                    "confidence": round(min(max(rank_pct, 0.0), 1.0), 4),
                    "signal_score": round(score, 6),
                    "rank_pct": round(rank_pct, 4),
                    "reason": "holdout" if rec.is_holdout else "walk_forward_oos",
                }
            )
        payload = build_signal_export_v2(
            symbol=str(sym),
            interval=str(metrics_row["interval"]),
            exp_id=str(metrics_row["exp_id"]),
            market=str(metrics_row["market"]),
            signals=sigs,
            research_metrics=research_metrics,
            production_ready=False,
        )
        write_signal_export_v2(payload, out_dir)

    latest_ts = ranked["timestamp"].max()
    latest_rows = (
        ranked.loc[ranked["timestamp"] == latest_ts]
        .sort_values("score", ascending=False)
        [["symbol", "score", "rank_pct", "close"]]
        .assign(
            score=lambda d: d["score"].round(6),
            rank_pct=lambda d: d["rank_pct"].round(4),
            close=lambda d: d["close"].round(6),
        )
        .to_dict(orient="records")
    )
    write_rankings_export(
        exp_id=str(metrics_row["exp_id"]),
        market=str(metrics_row["market"]),
        as_of_utc=pd.Timestamp(latest_ts).strftime("%Y-%m-%dT%H:%M:%SZ"),
        rankings_rows=latest_rows,
        out_dir=out_dir,
    )


def _atomic_write_csv(path: Path, df: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, path)
    return path


def run_worker(
    spec: ExperimentSpec,
    exp_dir: Path,
    *,
    worker_id: int = 0,
    num_workers: int = 1,
    smoke: bool = False,
    unlock_holdout: bool = False,
    export_dashboard_dir: Path | None = None,
) -> Path:
    """Execute one worker shard and atomically write shards/worker_<id>.csv."""
    configs = spec.default_configs(smoke=smoke)
    assigned = shard_configs(configs, worker_id=worker_id, num_workers=num_workers)
    if not assigned:
        raise ValueError(f"Worker {worker_id}/{num_workers} received 0 configs")

    rows: list[dict[str, Any]] = []
    best_row: dict[str, Any] | None = None
    best_panel: pd.DataFrame | None = None
    best_sharpe = float("-inf")

    for cfg in assigned:
        row, scored = evaluate_config(spec, cfg, smoke=smoke, unlock_holdout=unlock_holdout)
        rows.append(row)
        if float(row["net_sharpe"]) > best_sharpe:
            best_sharpe = float(row["net_sharpe"])
            best_row = row
            best_panel = scored

    shard_df = pd.DataFrame(rows)
    shard_path = Path(exp_dir) / "shards" / f"worker_{worker_id}.csv"
    _atomic_write_csv(shard_path, shard_df)

    if export_dashboard_dir is not None and best_row is not None and best_panel is not None:
        _export_panel_to_dashboard(
            scored_panel=best_panel,
            metrics_row=best_row,
            out_dir=Path(export_dashboard_dir),
            top_frac=float(best_row["top_frac"]),
        )
    return shard_path


def merge_shards(exp_dir: Path, out_filename: str = "leaderboard.csv") -> pd.DataFrame:
    """Merge all worker shard CSVs and compute multi-trial Deflated Sharpe Ratio."""
    shards_dir = Path(exp_dir) / "shards"
    shard_files = sorted(shards_dir.glob("worker_*.csv"))
    if not shard_files:
        raise FileNotFoundError(f"No shard CSV files found in {shards_dir}")

    merged = pd.concat([pd.read_csv(p) for p in shard_files], axis=0, ignore_index=True)
    n_trials = len(merged)
    dsr_multi: list[float] = []
    for rec in merged.itertuples(index=False):
        ppy = float(getattr(rec, "periods_per_year", 252.0))
        sr_per_period = float(rec.net_sharpe) / (ppy ** 0.5) if ppy > 0 else 0.0
        dsr_multi.append(
            deflated_sharpe_ratio(
                sharpe=sr_per_period,
                n_obs=int(rec.n_periods),
                n_trials=n_trials,
                skew=float(getattr(rec, "skew", 0.0)),
                kurtosis=float(getattr(rec, "kurtosis", 3.0)),
            )
        )
    merged["n_trials_merged"] = n_trials
    merged["dsr_multi_trial"] = dsr_multi
    merged = merged.sort_values("net_sharpe", ascending=False).reset_index(drop=True)
    _atomic_write_csv(Path(exp_dir) / out_filename, merged)
    return merged
