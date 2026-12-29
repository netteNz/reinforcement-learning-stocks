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
from src.research.progress import sweep_progress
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

    min_train = config.min_train_periods
    if min_train is None:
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
            vol_target_lag=config.vol_target_lag,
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
        vol_target_lag=config.vol_target_lag,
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
        "min_train_periods": min_train,
        "vol_target_lag": config.vol_target_lag,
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


def _config_trial_name(cfg: ExperimentConfig) -> str:
    return str(cfg.params.get("name", ""))


def _row_trial_name(row: dict[str, Any]) -> str:
    raw = row.get("params_json", "{}")
    if isinstance(raw, dict):
        return str(raw.get("name", ""))
    try:
        parsed = json.loads(str(raw))
        if isinstance(parsed, dict):
            return str(parsed.get("name", ""))
    except (ValueError, TypeError):
        pass
    return ""


def _compute_realized_btc_beta(
    weights_df: pd.DataFrame,
    panel: pd.DataFrame,
    benchmark_symbol: str = "BTC-USD",
) -> float | None:
    """Compute realized portfolio beta vs benchmark_symbol using aligned realized returns."""
    if weights_df.empty or panel.empty or "port_net_ret" not in weights_df.columns:
        return None
    port = (
        weights_df.dropna(subset=["port_net_ret"])
        .drop_duplicates(subset=["timestamp"], keep="last")[["timestamp", "port_net_ret"]]
        .copy()
    )
    if len(port) < 10:
        return None
    bench = panel.loc[panel["symbol"] == benchmark_symbol, ["timestamp", "fwd_return"]].dropna()
    if bench.empty:
        return None
    bench = bench.drop_duplicates(subset=["timestamp"], keep="last").rename(
        columns={"fwd_return": "bench_ret"}
    )
    port["timestamp"] = pd.to_datetime(port["timestamp"], utc=True)
    bench["timestamp"] = pd.to_datetime(bench["timestamp"], utc=True)
    aligned = port.merge(bench, on="timestamp", how="inner").dropna()
    if len(aligned) < 10:
        return None
    rp = aligned["port_net_ret"].to_numpy(dtype=np.float64)
    rb = aligned["bench_ret"].to_numpy(dtype=np.float64)
    var_b = float(np.var(rb, ddof=1))
    if var_b <= 1e-12:
        return None
    cov_pb = float(np.cov(rp, rb, ddof=1)[0, 1])
    beta = cov_pb / var_b
    return beta if np.isfinite(beta) else None


def _export_panel_to_dashboard(
    *,
    scored_panel: pd.DataFrame,
    metrics_row: dict[str, Any],
    config: ExperimentConfig,
    out_dir: Path,
    venue: str = "",
) -> None:
    if scored_panel.empty:
        return

    unlock_holdout = bool(metrics_row.get("holdout_unlocked", False))
    if not unlock_holdout:
        export_panel = scored_panel.loc[~scored_panel["is_holdout"]].copy()
        cutoff = pd.Timestamp(config.holdout_start, tz="UTC")
        ts_check = pd.to_datetime(export_panel["timestamp"], utc=True)
        if (ts_check >= cutoff).any():
            raise ValueError(
                f"Holdout leakage blocked: export_panel has rows >= {config.holdout_start} "
                "while holdout_unlocked is False"
            )
    else:
        export_panel = scored_panel.copy()

    if export_panel.empty:
        return

    export_panel["timestamp"] = pd.to_datetime(export_panel["timestamp"], utc=True)
    ppy = float(
        metrics_row.get(
            "periods_per_year",
            _periods_per_year(config.interval, config.market, config.rebalance_step),
        )
    )
    rebal_panel = _subsample_rebalance_dates(export_panel, config.rebalance_step)
    pnl_col = REALIZED_RETURN_COL if REALIZED_RETURN_COL in export_panel.columns else "fwd_return"
    _, weights_df = long_short_bucket_metrics(
        rebal_panel,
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
        vol_target_lag=config.vol_target_lag,
        beta_col=config.beta_col,
        beta_hedge_symbol=config.beta_hedge_symbol,
        beta_hedge_cap=config.beta_hedge_cap,
        return_weights=True,
        include_live_bar=True,
    )

    ranked = export_panel.copy()
    ranked["rank_pct"] = ranked.groupby("timestamp")["score"].rank(pct=True)

    w_merge = weights_df[["timestamp", "symbol", "target_weight", "btc_hedge_weight", "vol_scale"]].copy()
    w_merge["timestamp"] = pd.to_datetime(w_merge["timestamp"], utc=True)
    ranked = ranked.merge(w_merge, on=["timestamp", "symbol"], how="left")
    if config.rebalance_step > 1:
        ranked = ranked.sort_values(["symbol", "timestamp"], kind="mergesort")
        ffill_cols = ["target_weight", "btc_hedge_weight", "vol_scale"]
        ranked[ffill_cols] = ranked.groupby("symbol", sort=False)[ffill_cols].ffill(
            limit=config.rebalance_step - 1
        )
    ranked["target_weight"] = ranked["target_weight"].fillna(0.0).astype(float)
    ranked["btc_hedge_weight"] = ranked["btc_hedge_weight"].fillna(0.0).astype(float)
    ranked["vol_scale"] = ranked["vol_scale"].fillna(1.0).astype(float)

    bench_sym = config.beta_hedge_symbol or "BTC-USD"
    btc_beta = (
        _compute_realized_btc_beta(weights_df, export_panel, benchmark_symbol=bench_sym)
        if config.market == "crypto"
        else None
    )
    resolved_venue = venue or ("binance_perp" if config.market == "crypto" else "us_equities")
    trial_name = _row_trial_name(metrics_row) or _config_trial_name(config)

    research_metrics: dict[str, Any] = {
        "trial_name": trial_name,
        "venue": resolved_venue,
        "mean_ic": round(float(metrics_row["mean_ic"]), 6),
        "ic_ir": round(float(metrics_row["ic_ir"]), 4),
        "gross_sharpe": round(float(metrics_row.get("gross_sharpe", 0.0)), 4),
        "net_sharpe": round(float(metrics_row["net_sharpe"]), 4),
        "max_drawdown": round(float(metrics_row.get("max_drawdown", 0.0)), 4),
        "cum_return_net": round(float(metrics_row.get("cum_return_net", 0.0)), 4),
        "avg_turnover": round(float(metrics_row.get("avg_turnover", 0.0)), 4),
        "btc_beta": round(float(btc_beta), 4) if btc_beta is not None else None,
        "dsr": round(float(metrics_row["dsr_single_trial"]), 4),
        "n_periods": int(metrics_row.get("n_periods", 0)),
        "holdout_start": metrics_row["holdout_start"],
        "holdout_unlocked": unlock_holdout,
    }

    for sym, grp in ranked.groupby("symbol", sort=True):
        grp_sorted = grp.sort_values("timestamp")
        sigs = []
        for rec in grp_sorted.itertuples(index=False):
            ts_unix = int(pd.Timestamp(rec.timestamp).timestamp())
            has_rank = np.isfinite(rec.rank_pct)
            has_score = np.isfinite(rec.score)
            rank_pct = round(float(rec.rank_pct), 4) if has_rank else None
            confidence = round(min(max(float(rec.rank_pct), 0.0), 1.0), 4) if has_rank else None
            score = round(float(rec.score), 6) if has_score else None
            tw = float(rec.target_weight)
            hw = float(rec.btc_hedge_weight)
            action = 1 if tw > 1e-6 else (-1 if tw < -1e-6 else 0)
            if rec.is_holdout:
                reason = "holdout"
            elif config.beta_hedge_symbol and str(sym) == config.beta_hedge_symbol and abs(hw) > 1e-6:
                reason = "beta_hedge_overlay"
            elif action != 0 and not has_score:
                reason = "tranche_rolloff_ineligible"
            else:
                reason = "walk_forward_oos"
            sigs.append(
                {
                    "date": ts_unix,
                    "price": float(rec.close),
                    "action": action,
                    "target_weight": round(tw, 6),
                    "confidence": confidence,
                    "signal_score": score,
                    "rank_pct": rank_pct,
                    "reason": reason,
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
    latest_slice = ranked.loc[ranked["timestamp"] == latest_ts].sort_values(
        ["target_weight", "score"], ascending=[False, False]
    )
    latest_hedge_w = float(latest_slice["btc_hedge_weight"].iloc[0]) if not latest_slice.empty else 0.0
    latest_vol_scale = float(latest_slice["vol_scale"].iloc[0]) if not latest_slice.empty else 1.0
    latest_rows: list[dict[str, Any]] = []
    for rec in latest_slice.itertuples(index=False):
        tw = float(rec.target_weight)
        hw = float(rec.btc_hedge_weight)
        action = 1 if tw > 1e-6 else (-1 if tw < -1e-6 else 0)
        if config.beta_hedge_symbol and str(rec.symbol) == config.beta_hedge_symbol and abs(hw) > 1e-6 and abs(tw - hw) < 1e-5:
            side = "HEDGE"
        elif action > 0:
            side = "LONG"
        elif action < 0:
            side = "SHORT"
        else:
            side = "FLAT"
        latest_rows.append(
            {
                "symbol": str(rec.symbol),
                "score": round(float(rec.score), 6) if np.isfinite(rec.score) else None,
                "rank_pct": round(float(rec.rank_pct), 4) if np.isfinite(rec.rank_pct) else None,
                "close": round(float(rec.close), 6),
                "target_weight": round(tw, 6),
                "action": action,
                "side": side,
            }
        )

    write_rankings_export(
        exp_id=str(metrics_row["exp_id"]),
        market=str(metrics_row["market"]),
        as_of_utc=pd.Timestamp(latest_ts).strftime("%Y-%m-%dT%H:%M:%SZ"),
        rankings_rows=latest_rows,
        out_dir=out_dir,
        trial_name=trial_name,
        venue=resolved_venue,
        production_ready=False,
        btc_hedge_weight=latest_hedge_w,
        vol_scale=latest_vol_scale,
        research_metrics=research_metrics,
    )


def _atomic_write_csv(path: Path, df: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, path)
    return path


def _select_export_candidate(
    candidates: list[tuple[ExperimentConfig, dict[str, Any], pd.DataFrame]],
    *,
    explicit_trial: str | None = None,
    default_trial: str | None = None,
) -> tuple[ExperimentConfig, dict[str, Any], pd.DataFrame]:
    """Select trial to export: explicit name -> spec default -> gate-passing best Sharpe."""
    if not candidates:
        raise ValueError("No evaluated candidates available for dashboard export")

    if explicit_trial:
        for item in candidates:
            if _config_trial_name(item[0]) == explicit_trial:
                return item
        available = sorted({_config_trial_name(c[0]) for c in candidates})
        raise ValueError(
            f"Requested --export-trial {explicit_trial!r} not found in assigned shard; "
            f"available: {available}"
        )

    if default_trial:
        for item in candidates:
            if _config_trial_name(item[0]) == default_trial:
                return item

    def _rank_key(item: tuple[ExperimentConfig, dict[str, Any], pd.DataFrame]) -> tuple[bool, bool, float]:
        row = item[1]
        net_sr = float(row.get("net_sharpe", float("-inf")))
        max_dd = float(row.get("max_drawdown", -1.0))
        passes_dd = max_dd > -0.35
        passes_dd_and_sr = passes_dd and (net_sr > 1.50)
        return (passes_dd_and_sr, passes_dd, net_sr)

    return max(candidates, key=_rank_key)


def run_worker(
    spec: ExperimentSpec,
    exp_dir: Path,
    *,
    worker_id: int = 0,
    num_workers: int = 1,
    smoke: bool = False,
    unlock_holdout: bool = False,
    export_dashboard_dir: Path | None = None,
    export_trial: str | None = None,
) -> Path:
    """Execute one worker shard and atomically write shards/worker_<id>.csv."""
    configs = spec.default_configs(smoke=smoke)
    assigned = shard_configs(configs, worker_id=worker_id, num_workers=num_workers)
    if not assigned:
        raise ValueError(f"Worker {worker_id}/{num_workers} received 0 configs")

    rows: list[dict[str, Any]] = []
    candidates: list[tuple[ExperimentConfig, dict[str, Any], pd.DataFrame]] = []

    with sweep_progress(f"{spec.exp_id} worker {worker_id}", len(assigned)) as progress:
        for cfg in assigned:
            progress.update(status=_config_trial_name(cfg))
            row, scored = evaluate_config(spec, cfg, smoke=smoke, unlock_holdout=unlock_holdout)
            rows.append(row)
            if export_dashboard_dir is not None:
                candidates.append((cfg, row, scored))
            progress.advance()

    shard_df = pd.DataFrame(rows)
    shard_path = Path(exp_dir) / "shards" / f"worker_{worker_id}.csv"
    _atomic_write_csv(shard_path, shard_df)

    if export_dashboard_dir is not None and candidates:
        default_trial = getattr(spec, "default_export_trial", None)
        exp_cfg, exp_row, exp_panel = _select_export_candidate(
            candidates,
            explicit_trial=export_trial,
            default_trial=str(default_trial) if default_trial else None,
        )
        _export_panel_to_dashboard(
            scored_panel=exp_panel,
            metrics_row=exp_row,
            config=exp_cfg,
            out_dir=Path(export_dashboard_dir),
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
