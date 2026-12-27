"""Anti-overfit validation utilities: holdout vault, purged WF, Rank IC, and DSR."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

_EULER_GAMMA = 0.5772156649015329


def enforce_holdout_vault(
    panel: pd.DataFrame,
    holdout_start: str,
    unlock_holdout: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split panel into dev rows (< holdout_start) and locked holdout rows (>= holdout_start).

    When unlock_holdout is False (default), the returned holdout DataFrame is empty
    so exploratory code cannot accidentally touch or leak future holdout rows.
    """
    ts = pd.to_datetime(panel["timestamp"], utc=True)
    cutoff = pd.Timestamp(holdout_start, tz="UTC")
    dev_mask = ts < cutoff
    dev_df = panel.loc[dev_mask].copy()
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


def long_short_bucket_metrics(
    scored_panel: pd.DataFrame,
    score_col: str = "score",
    target_col: str = "fwd_return",
    top_frac: float = 0.2,
    fee_bps: float = 5.0,
    spread_bps: float = 5.0,
    long_only: bool = False,
    periods_per_year: float = 252.0,
) -> dict[str, float]:
    """Compute gross/net Sharpe, turnover, drawdown, and higher moments for bucket portfolios.

    Uses full L1 one-way traded notional sum(|w_t - w_{t-1}|) * (fee_bps + spread_bps) / 1e4
    so entry/exit/rebalance costs are modeled conservatively without look-ahead.
    """
    cost_rate = (fee_bps + spread_bps) / 10_000.0
    prev_weights: dict[str, float] = {}
    gross_rets: list[float] = []
    net_rets: list[float] = []
    turnovers: list[float] = []

    for _, grp in scored_panel.groupby("timestamp", sort=True):
        valid = grp[["symbol", score_col, target_col]].replace([np.inf, -np.inf], np.nan).dropna()
        n = len(valid)
        if n < 2:
            continue
        k = max(1, int(math.floor(n * top_frac)))
        ordered = valid.sort_values(score_col, ascending=False, kind="mergesort")
        top = ordered.iloc[:k]
        weights: dict[str, float] = {str(s): 1.0 / k for s in top["symbol"]}

        if not long_only:
            bottom = ordered.iloc[-k:]
            for s in bottom["symbol"]:
                sym = str(s)
                weights[sym] = weights.get(sym, 0.0) - (1.0 / k)

        all_syms = set(prev_weights) | set(weights)
        turnover = sum(abs(weights.get(s, 0.0) - prev_weights.get(s, 0.0)) for s in all_syms)
        ret_map = dict(zip(valid["symbol"].astype(str), valid[target_col].astype(float)))
        gross = sum(w * ret_map.get(s, 0.0) for s, w in weights.items())
        net = gross - turnover * cost_rate

        gross_rets.append(gross)
        net_rets.append(net)
        turnovers.append(turnover)
        prev_weights = weights

    if len(net_rets) < 2:
        return {
            "gross_sharpe": 0.0,
            "net_sharpe": 0.0,
            "avg_turnover": float(np.mean(turnovers)) if turnovers else 0.0,
            "max_drawdown": 0.0,
            "cum_return_net": 0.0,
            "skew": 0.0,
            "kurtosis": 3.0,
            "n_periods": int(len(net_rets)),
        }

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

    return {
        "gross_sharpe": gross_sharpe,
        "net_sharpe": net_sharpe,
        "avg_turnover": float(np.mean(turnovers)),
        "max_drawdown": max_dd,
        "cum_return_net": cum_ret,
        "skew": skew,
        "kurtosis": kurt,
        "n_periods": int(len(n_arr)),
    }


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
