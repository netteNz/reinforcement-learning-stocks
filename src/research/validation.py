"""Anti-overfit validation utilities: holdout vault, purged WF, Rank IC, and DSR."""

from __future__ import annotations

import collections
import math

import numpy as np
import pandas as pd
from scipy import stats

_EULER_GAMMA = 0.5772156649015329
_VAULT_LABEL_COLS: tuple[str, ...] = ("fwd_return", "realized_return", "fwd_funding_1d")


def enforce_holdout_vault(
    panel: pd.DataFrame,
    holdout_start: str,
    unlock_holdout: bool = False,
    *,
    label_horizon_bars: int = 0,
    label_cols: tuple[str, ...] = _VAULT_LABEL_COLS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split panel into dev rows (< holdout_start) and locked holdout rows (>= holdout_start).

    When unlock_holdout is False (default), the returned holdout DataFrame is empty
    so exploratory code cannot accidentally touch or leak future holdout rows.

    When label_horizon_bars > 0, forward label columns are nulled (NaN) on the trailing
    `label_horizon_bars` unique UTC timestamps of `dev_df` — and on the trailing
    `label_horizon_bars` dev rows of any symbol present in holdout (blocking archive-gap
    straddlers) — without dropping the rows themselves, so rolling feature warm-up into
    holdout remains contiguous and `len(dev_df) + len(holdout_df) == len(panel)`.
    Defaults to 0 so direct diagnostic callers (e.g. `cross_venue_check.py`) stay unpurged.
    """
    if label_horizon_bars < 0:
        raise ValueError(f"label_horizon_bars must be >= 0, got {label_horizon_bars}")
    ts = pd.to_datetime(panel["timestamp"], utc=True)
    cutoff = pd.Timestamp(holdout_start, tz="UTC")
    dev_mask = ts < cutoff
    dev_df = panel.loc[dev_mask].copy()
    if label_horizon_bars > 0 and not dev_df.empty:
        present_labels = [c for c in label_cols if c in dev_df.columns]
        if present_labels:
            dev_ts = ts.loc[dev_mask]
            unique_dev_ts = np.sort(dev_ts.unique())
            purge_ts = set(unique_dev_ts[-label_horizon_bars:])
            purge_mask = dev_ts.isin(purge_ts)
            if "symbol" in dev_df.columns and (~dev_mask).any():
                holdout_syms = set(panel.loc[~dev_mask, "symbol"].astype(str).unique())
                in_holdout = dev_df["symbol"].astype(str).isin(holdout_syms)
                if in_holdout.any():
                    sym_ts = dev_df.loc[in_holdout].assign(_ts=dev_ts.loc[in_holdout]).sort_values(
                        ["symbol", "_ts"], kind="mergesort"
                    )
                    tail_idx = sym_ts.groupby("symbol", sort=False).tail(label_horizon_bars).index
                    purge_mask = purge_mask | dev_df.index.isin(tail_idx)
            dev_df.loc[purge_mask, present_labels] = np.nan
    if not unlock_holdout:
        return dev_df, panel.iloc[0:0].copy()
    holdout_df = panel.loc[~dev_mask].copy()
    return dev_df, holdout_df


def purged_walk_forward_splits(
    timestamps: pd.Series,
    n_splits: int = 5,
    purge_bars: int = 5,
    embargo_bars: int = 5,
    min_train_periods: int = 30,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate expanding-window purged walk-forward (train_pos, test_pos) index splits.

    All rows sharing a timestamp stay in the same fold. For every split:
        max(train_ts_idx) <= min(test_ts_idx) - purge_bars - 1
    and consecutive test windows are separated by at least embargo_bars periods.
    """
    if n_splits < 1:
        raise ValueError("n_splits must be >= 1")
    if purge_bars < 0 or embargo_bars < 0:
        raise ValueError("purge_bars and embargo_bars must be >= 0")

    ts_utc = pd.to_datetime(timestamps, utc=True)
    unique_ts = np.sort(ts_utc.unique())
    n_unique = len(unique_ts)

    available = n_unique - min_train_periods - purge_bars
    if available < n_splits:
        raise ValueError(
            f"Not enough unique timestamps ({n_unique}) for n_splits={n_splits}, "
            f"min_train_periods={min_train_periods}, purge_bars={purge_bars}"
        )

    # Reserve embargo gaps between consecutive test blocks so windows never collide.
    total_embargo = embargo_bars * max(n_splits - 1, 0)
    usable_test = available - total_embargo
    if usable_test < n_splits:
        raise ValueError(
            f"Not enough unique timestamps ({n_unique}) after embargo_bars={embargo_bars}"
        )

    test_size = usable_test // n_splits
    ts_to_rank = pd.Series(np.arange(n_unique, dtype=np.int64), index=unique_ts)
    ranks = ts_utc.map(ts_to_rank).to_numpy()

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    first_test_start = min_train_periods + purge_bars
    for fold in range(n_splits):
        test_start = first_test_start + fold * (test_size + embargo_bars)
        test_end = test_start + test_size if fold < n_splits - 1 else n_unique
        train_end = test_start - purge_bars  # exclusive upper bound on rank

        train_idx = np.flatnonzero(ranks < train_end)
        test_idx = np.flatnonzero((ranks >= test_start) & (ranks < test_end))
        if len(train_idx) == 0 or len(test_idx) == 0:
            raise ValueError(f"Split {fold} produced an empty train or test fold")
        splits.append((train_idx, test_idx))

    return splits


def cross_sectional_rank_ic(
    scored_panel: pd.DataFrame,
    score_col: str = "score",
    target_col: str = "fwd_return",
) -> dict[str, float]:
    """Compute per-timestamp Spearman Rank IC and unannualized per-period IC-IR."""
    ics: list[float] = []
    for _, grp in scored_panel.groupby("timestamp", sort=True):
        valid = grp[[score_col, target_col]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(valid) < 3:
            continue
        if valid[score_col].nunique() < 2 or valid[target_col].nunique() < 2:
            continue
        corr, _ = stats.spearmanr(valid[score_col], valid[target_col])
        if np.isfinite(corr):
            ics.append(float(corr))

    if not ics:
        return {
            "mean_ic": 0.0,
            "ic_std": 0.0,
            "ic_ir": 0.0,
            "hit_rate_pos_ic": 0.0,
            "n_periods": 0,
        }

    arr = np.asarray(ics, dtype=np.float64)
    mean_ic = float(arr.mean())
    ic_std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    ic_ir = float(mean_ic / ic_std) if ic_std > 1e-12 else 0.0
    hit_rate = float((arr > 0.0).mean())
    return {
        "mean_ic": mean_ic,
        "ic_std": ic_std,
        "ic_ir": ic_ir,
        "hit_rate_pos_ic": hit_rate,
        "n_periods": int(len(arr)),
    }


def _bucket_weights(
    bucket: pd.DataFrame,
    sign: float,
    vol_col: str | None,
) -> dict[str, float]:
    if bucket.empty:
        return {}
    if vol_col is not None and vol_col in bucket.columns:
        vols = np.clip(bucket[vol_col].to_numpy(dtype=np.float64), 0.01, 0.25)
        inv_v = 1.0 / vols
        total = float(inv_v.sum())
        if total > 0.0 and np.isfinite(total):
            w_arr = sign * (inv_v / total)
            return {str(s): float(w) for s, w in zip(bucket["symbol"], w_arr)}
    eq = sign / len(bucket)
    return {str(s): eq for s in bucket["symbol"]}


def long_short_bucket_metrics(
    scored_panel: pd.DataFrame,
    score_col: str = "score",
    target_col: str = "fwd_return",
    top_frac: float = 0.2,
    fee_bps: float = 5.0,
    spread_bps: float = 5.0,
    long_only: bool = False,
    periods_per_year: float = 252.0,
    vol_col: str | None = None,
    long_block_col: str | None = None,
    tranche_days: int = 1,
    target_vol_ann: float | None = None,
    vol_target_window: int = 20,
    beta_col: str | None = None,
    beta_hedge_symbol: str | None = None,
    beta_hedge_cap: float = 0.75,
    *,
    vol_target_lag: int = 0,
    return_weights: bool = False,
    include_live_bar: bool = False,
) -> dict[str, float] | tuple[dict[str, float], pd.DataFrame]:
    """Compute gross/net Sharpe, turnover, drawdown, and higher moments for bucket portfolios.

    Supports optional:
      - `vol_col`: inverse-volatility weighting within long/short buckets (clipped to [0.01, 0.25])
      - `long_block_col`: boolean flag excluding distressed symbols from the long bucket only
      - `tranche_days`: overlapping H-day tranche weight averaging (eliminates rebalance-phase luck)
      - `target_vol_ann`: strictly lagged trailing-window portfolio vol-targeting (capped at 1.0x)
      - `vol_target_lag`: also ignore the latest L period returns (not yet known at decision time)
      - `beta_col` + `beta_hedge_symbol`: causal ex-ante beta hedge overlay (capped at +/-beta_hedge_cap)
      - `return_weights`: when True, returns `(metrics_dict, weights_df)` with post-tranche,
        post-hedge, post-vol-target weights and realized period net returns
      - `include_live_bar`: when True, emits causal weights on trailing bars whose `target_col`
        is NaN without updating return/vol-target statistics

    Uses full L1 one-way traded notional sum(|w_t - w_{t-1}|) * (fee_bps + spread_bps) / 1e4
    so entry/exit/rebalance costs are modeled conservatively without look-ahead.

    Selection never looks at `target_col`: whether a coin's next return exists is unknown at
    trade time. A held coin whose return is missing books 0.0 and is reported via `n_missing_fwd_held`
    (coin-periods) and `missing_fwd_gross_weight` (their summed absolute weight). Specs that know
    more than "missing" (a price without funding, a collapse inside a multi-day window) should
    supply a `realized_return` column, which the runner passes as `target_col`.
    """
    if tranche_days < 1:
        raise ValueError(f"tranche_days must be >= 1, got {tranche_days}")
    if beta_hedge_cap < 0.0:
        raise ValueError(f"beta_hedge_cap must be >= 0, got {beta_hedge_cap}")
    if vol_target_lag < 0:
        raise ValueError(f"vol_target_lag must be >= 0, got {vol_target_lag}")
    cost_rate = (fee_bps + spread_bps) / 10_000.0
    prev_weights: dict[str, float] = {}
    prev_ts: pd.Timestamp | None = None
    tranche_queue: collections.deque[dict[str, float]] = collections.deque(maxlen=tranche_days)
    unscaled_rets: list[float] = []
    gross_rets: list[float] = []
    net_rets: list[float] = []
    turnovers: list[float] = []
    weight_records: list[dict[str, object]] = []
    n_missing_fwd_held = 0
    missing_fwd_gross_weight = 0.0

    use_vol = vol_col is not None and vol_col in scored_panel.columns
    use_block = long_block_col is not None and long_block_col in scored_panel.columns
    use_beta = (
        beta_col is not None
        and beta_hedge_symbol is not None
        and beta_col in scored_panel.columns
    )
    weight_req_cols = ["symbol", score_col]
    if use_vol:
        weight_req_cols.append(vol_col)  # type: ignore[arg-type]
    if use_block:
        weight_req_cols.append(long_block_col)  # type: ignore[arg-type]
    if use_beta:
        weight_req_cols.append(beta_col)  # type: ignore[arg-type]

    target_daily_vol = (
        target_vol_ann / math.sqrt(periods_per_year)
        if target_vol_ann is not None and periods_per_year > 0.0
        else None
    )

    for ts, grp in scored_panel.groupby("timestamp", sort=True):
        valid = grp[weight_req_cols].replace([np.inf, -np.inf], np.nan).dropna()
        target_series = grp[target_col].astype(float).replace([np.inf, -np.inf], np.nan)
        n = len(valid)
        priced_valid = int(target_series.loc[valid.index].notna().sum())
        # Fewer than 2 selectable coins have a return (e.g. trailing bars): no period to score.
        if n < 2 or (not include_live_bar and priced_valid < 2):
            continue

        ts_utc = pd.Timestamp(ts)
        if ts_utc.tzinfo is None:
            ts_utc = ts_utc.tz_localize("UTC")
        if prev_ts is not None and (ts_utc - prev_ts) > pd.Timedelta(days=3):
            tranche_queue.clear()
        prev_ts = ts_utc

        k = max(1, int(math.floor(n * top_frac)))
        if use_block:
            blocked_mask = valid[long_block_col].astype(bool)  # type: ignore[index]
            long_pool = valid.loc[~blocked_mask]
        else:
            long_pool = valid

        ordered_long = long_pool.sort_values(score_col, ascending=False, kind="mergesort")
        k_long = min(k, len(ordered_long))
        top = ordered_long.iloc[:k_long]
        top_syms = set(top["symbol"].astype(str))

        raw_weights = _bucket_weights(top, +1.0, vol_col if use_vol else None)

        if not long_only:
            ordered_short = valid.sort_values(score_col, ascending=True, kind="mergesort")
            if len(valid) < k_long + k:
                ordered_short = ordered_short.loc[~ordered_short["symbol"].astype(str).isin(top_syms)]
            bottom = ordered_short.iloc[: min(k, len(ordered_short))]
            short_weights = _bucket_weights(bottom, -1.0, vol_col if use_vol else None)
            for sym, w in short_weights.items():
                raw_weights[sym] = raw_weights.get(sym, 0.0) + w

        tranche_queue.append(raw_weights)
        if tranche_days > 1:
            q_len = float(len(tranche_queue))
            all_q_syms: set[str] = set()
            for wd in tranche_queue:
                all_q_syms.update(wd.keys())
            tranche_weights = {
                s: sum(wd.get(s, 0.0) for wd in tranche_queue) / q_len for s in all_q_syms
            }
        else:
            tranche_weights = raw_weights

        # Apply strictly causal ex-ante beta hedge BEFORE vol-targeting, turnover, and P&L.
        hedge_w = 0.0
        if use_beta and beta_hedge_symbol is not None:
            valid_syms = set(valid["symbol"].astype(str))
            if beta_hedge_symbol in valid_syms:
                # Every row, like ret_map below: tranche-held coins without a score still carry beta.
                beta_map = {
                    s: float(b)
                    for s, b in zip(grp["symbol"].astype(str), grp[beta_col].astype(float))  # type: ignore[index]
                    if np.isfinite(b)
                }
                port_beta = sum(w * beta_map.get(s, 0.0) for s, w in tranche_weights.items())
                hedge_w = -float(np.clip(port_beta, -beta_hedge_cap, beta_hedge_cap))
                tranche_weights = dict(tranche_weights)
                tranche_weights[beta_hedge_symbol] = tranche_weights.get(beta_hedge_symbol, 0.0) + hedge_w

        # Strictly lagged portfolio vol-target (uses ONLY unscaled returns from <= t-1).
        n_known = len(unscaled_rets) - vol_target_lag
        if target_daily_vol is not None and n_known >= vol_target_window:
            known = unscaled_rets[n_known - vol_target_window : n_known]
            realized_vol = float(np.std(known, ddof=1))
            scale = min(1.0, target_daily_vol / realized_vol) if realized_vol > 1e-12 else 1.0
        else:
            scale = 1.0

        scaled_hedge_w = float(hedge_w * scale)
        final_weights = {s: w * scale for s, w in tranche_weights.items()}

        has_realized_ret = priced_valid >= 2
        if has_realized_ret:
            all_syms = set(prev_weights) | set(final_weights)
            turnover = sum(abs(final_weights.get(s, 0.0) - prev_weights.get(s, 0.0)) for s in all_syms)
            # Use every row on this date, not just `valid`: a coin held from an earlier tranche
            # may have lost its score today but still moves the portfolio.
            ret_map = {
                s: float(r) for s, r in zip(grp["symbol"].astype(str), target_series) if np.isfinite(r)
            }
            for s, w in final_weights.items():
                if abs(w) > 1e-12 and s not in ret_map:
                    n_missing_fwd_held += 1
                    missing_fwd_gross_weight += abs(w)
            gross_unscaled = sum(w * ret_map.get(s, 0.0) for s, w in tranche_weights.items())
            gross = gross_unscaled * scale
            net = gross - turnover * cost_rate

            gross_rets.append(gross)
            net_rets.append(net)
            turnovers.append(turnover)
            unscaled_rets.append(gross_unscaled)
            port_net_ret = float(net)
        else:
            # Live bar without realized return: expose causal weights without mutating stats.
            port_net_ret = float("nan")

        if return_weights:
            emit_syms = sorted(
                set(valid["symbol"].astype(str))
                | {s for s, w in final_weights.items() if abs(w) > 1e-12}
            )
            for sym in emit_syms:
                weight_records.append(
                    {
                        "timestamp": ts_utc,
                        "symbol": sym,
                        "target_weight": float(final_weights.get(sym, 0.0)),
                        "btc_hedge_weight": scaled_hedge_w,
                        "vol_scale": float(scale),
                        "port_net_ret": port_net_ret,
                    }
                )

        prev_weights = final_weights

    if len(net_rets) < 2:
        metrics_dict = {
            "gross_sharpe": 0.0,
            "net_sharpe": 0.0,
            "avg_turnover": float(np.mean(turnovers)) if turnovers else 0.0,
            "max_drawdown": 0.0,
            "cum_return_net": 0.0,
            "skew": 0.0,
            "kurtosis": 3.0,
            "n_periods": int(len(net_rets)),
            "n_missing_fwd_held": n_missing_fwd_held,
            "missing_fwd_gross_weight": missing_fwd_gross_weight,
        }
        if not return_weights:
            return metrics_dict
        weights_df = pd.DataFrame(
            weight_records,
            columns=["timestamp", "symbol", "target_weight", "btc_hedge_weight", "vol_scale", "port_net_ret"],
        )
        return metrics_dict, weights_df

    g_arr = np.asarray(gross_rets, dtype=np.float64)
    n_arr = np.asarray(net_rets, dtype=np.float64)
    scale = math.sqrt(periods_per_year)
    g_std = float(g_arr.std(ddof=1))
    n_std = float(n_arr.std(ddof=1))
    gross_sharpe = float(g_arr.mean() / g_std * scale) if g_std > 1e-12 else 0.0
    net_sharpe = float(n_arr.mean() / n_std * scale) if n_std > 1e-12 else 0.0

    equity = np.cumprod(1.0 + np.clip(n_arr, -0.999, None))
    peaks = np.maximum.accumulate(equity)
    max_dd = float(np.min((equity - peaks) / peaks)) if len(equity) > 0 else 0.0
    cum_ret = float(equity[-1] - 1.0) if len(equity) > 0 else 0.0

    skew = float(stats.skew(n_arr, bias=False)) if n_std > 1e-12 and len(n_arr) > 2 else 0.0
    # Pearson kurtosis (normal = 3.0) as expected by deflated_sharpe_ratio.
    kurt = (
        float(stats.kurtosis(n_arr, fisher=False, bias=False))
        if n_std > 1e-12 and len(n_arr) > 3
        else 3.0
    )
    if not np.isfinite(skew):
        skew = 0.0
    if not np.isfinite(kurt):
        kurt = 3.0

    metrics_dict = {
        "gross_sharpe": gross_sharpe,
        "net_sharpe": net_sharpe,
        "avg_turnover": float(np.mean(turnovers)),
        "max_drawdown": max_dd,
        "cum_return_net": cum_ret,
        "skew": skew,
        "kurtosis": kurt,
        "n_periods": int(len(n_arr)),
        "n_missing_fwd_held": n_missing_fwd_held,
        "missing_fwd_gross_weight": missing_fwd_gross_weight,
    }
    if not return_weights:
        return metrics_dict
    weights_df = pd.DataFrame(
        weight_records,
        columns=["timestamp", "symbol", "target_weight", "btc_hedge_weight", "vol_scale", "port_net_ret"],
    )
    return metrics_dict, weights_df


def deflated_sharpe_ratio(
    sharpe: float,
    n_obs: int,
    n_trials: int,
    skew: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio probability in [0, 1].

    Estimates the probability that the observed (non-annualized or consistently
    scaled) Sharpe exceeds the expected maximum Sharpe from `n_trials` pure-noise runs.
    """
    if n_obs <= 2 or not np.isfinite(sharpe):
        return 0.0

    trials = max(int(n_trials), 1)
    denom_sq = 1.0 - skew * sharpe + ((kurtosis - 1.0) / 4.0) * (sharpe ** 2)
    if denom_sq <= 1e-12:
        return 0.0

    sr_std = math.sqrt(denom_sq / (n_obs - 1))
    if trials == 1:
        sr_star = 0.0
    else:
        # Expected maximum of N standard normals (Euler-Mascheroni approximation).
        z1 = float(stats.norm.ppf(1.0 - 1.0 / trials))
        z2 = float(stats.norm.ppf(1.0 - 1.0 / (trials * math.e)))
        sr_star = sr_std * ((1.0 - _EULER_GAMMA) * z1 + _EULER_GAMMA * z2)

    z = (sharpe - sr_star) / sr_std
    prob = float(stats.norm.cdf(z))
    return float(np.clip(prob, 0.0, 1.0)) if np.isfinite(prob) else 0.0


def newey_west_t(series: pd.Series, lags: int = 21) -> float:
    """t-stat of the mean with Bartlett-weighted autocovariances; NaN when undefined."""
    x = series.to_numpy(dtype=np.float64)
    n = len(x)
    if n < 2:
        return float("nan")
    e = x - x.mean()
    variance = float(e @ e) / n
    for lag in range(1, min(lags, n - 1) + 1):
        variance += 2.0 * (1.0 - lag / (lags + 1.0)) * float(e[lag:] @ e[:-lag]) / n
    if not variance > 0.0:
        return float("nan")
    return float(x.mean() / np.sqrt(variance / n))
