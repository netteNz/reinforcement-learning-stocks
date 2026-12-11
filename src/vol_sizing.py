"""Volatility-based position sizing: forecasts, target weights, a drift-aware simulator,
an exposure-matched constant control, and a date-block bootstrap. Pure functions on a
close-price array (RawClose); no TradingEnv, no RL.

Timing convention (matches TradingEnv's next_bar fills):
  * r[t] = p[t] / p[t-1] - 1 is known at close t.
  * A forecast or weight at bar t uses r[1..t] only.
  * The weight decided at close t is filled at close t+1, so it first earns r[t+2].
"""
from __future__ import annotations

from typing import Callable, Dict, Mapping, Tuple

import numpy as np
import pandas as pd

BARS_PER_YEAR = 252
TARGET_WARMUP = 252     # forecasts needed before the expanding-median target is defined
HAR_MIN_TRAIN = 252     # (X[t], r[t+1]^2) pairs needed before the first HAR fit
HAR_LAGS = (1, 5, 22)   # daily / weekly / monthly mean squared return


def simple_returns(prices: np.ndarray) -> np.ndarray:
    p = np.asarray(prices, dtype=np.float64)
    r = np.full(len(p), np.nan)
    r[1:] = p[1:] / p[:-1] - 1.0
    return r

# ---------------------------------------------------------------------------
# Forecasts of next-bar volatility (daily units), each causal in r
# ---------------------------------------------------------------------------

def forecast_realized(returns: np.ndarray, window: int = 20) -> np.ndarray:
    """Root-mean-square of the last `window` returns, including r[t]."""
    sq = pd.Series(np.asarray(returns, dtype=np.float64) ** 2)
    return np.sqrt(sq.rolling(window, min_periods=window).mean().to_numpy())


def forecast_ewma(returns: np.ndarray, lam: float = 0.94, seed_window: int = 20) -> np.ndarray:
    """RiskMetrics EWMA variance, seeded with the mean of the first `seed_window` squared returns."""
    r = np.asarray(returns, dtype=np.float64)
    out = np.full(len(r), np.nan)
    valid = np.flatnonzero(np.isfinite(r))
    if len(valid) < seed_window:
        return out
    first = valid[0]
    t0 = first + seed_window - 1
    var = float(np.mean(r[first:t0 + 1] ** 2))
    out[t0] = var
    for t in range(t0 + 1, len(r)):
        var = lam * var + (1.0 - lam) * r[t] ** 2
        out[t] = var
    return np.sqrt(out)


def _har_features(returns: np.ndarray) -> np.ndarray:
    sq = pd.Series(np.asarray(returns, dtype=np.float64) ** 2)
    cols = [sq.rolling(k, min_periods=k).mean().to_numpy() for k in HAR_LAGS]
    return np.column_stack([np.ones(len(sq))] + cols)


def forecast_har(returns: np.ndarray, refit: int = 63) -> np.ndarray:
    """HAR: r[t+1]^2 regressed on 1/5/22-day mean squared returns at t, by least squares.

    Refitted every `refit` bars on an expanding window. A fit at bar s only uses pairs
    whose label r[t+1]^2 is known by close s (t + 1 <= s); its coefficients forecast bars
    s .. s+refit-1. A non-positive fitted variance falls back to the 22-day mean square.
    """
    r = np.asarray(returns, dtype=np.float64)
    X = _har_features(r)
    y_next = np.full(len(r), np.nan)
    y_next[:-1] = r[1:] ** 2
    ok = np.isfinite(X).all(axis=1)
    out = np.full(len(r), np.nan)
    rows = np.flatnonzero(ok)
    if len(rows) == 0:
        return out
    first_x = rows[0]
    s = first_x + HAR_MIN_TRAIN
    while s < len(r):
        train = np.arange(first_x, s)  # t in [first_x, s-1]; label r[t+1] with t+1 <= s
        train = train[ok[train] & np.isfinite(y_next[train])]
        beta, *_ = np.linalg.lstsq(X[train], y_next[train], rcond=None)
        block = np.arange(s, min(s + refit, len(r)))
        var = X[block] @ beta
        fallback = X[block, -1]
        var = np.where(np.isfinite(var) & (var > 0), var, fallback)
        out[block] = np.sqrt(var)
        s += refit
    return out


FORECASTS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "realized": forecast_realized,
    "ewma": forecast_ewma,
    "har": forecast_har,
}

# ---------------------------------------------------------------------------
# Target weights
# ---------------------------------------------------------------------------

def target_weights(forecast: np.ndarray, scale: float = 1.0, warmup: int = TARGET_WARMUP) -> np.ndarray:
    """min(1, scale * target_vol / forecast), target_vol = median of the forecasts strictly before t.

    NaN until `warmup` forecasts exist.
    """
    f = pd.Series(np.asarray(forecast, dtype=np.float64))
    target_vol = f.expanding(min_periods=warmup).median().shift(1).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.minimum(1.0, scale * target_vol / f.to_numpy())
    return np.clip(w, 0.0, 1.0)

# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------

def _simulate(prices: np.ndarray, targets: np.ndarray, band: float, cost: float):
    p = np.asarray(prices, dtype=np.float64)
    tg = np.asarray(targets, dtype=np.float64)
    n = len(p)
    equity = np.ones(n)
    held = np.zeros(n)
    last_target = np.zeros(n)  # the weight last traded to, as of close t
    trades = 0
    for t in range(1, n):
        r = p[t] / p[t - 1] - 1.0
        h = held[t - 1]
        growth = 1.0 + h * r
        equity[t] = equity[t - 1] * growth
        drifted = h * (1.0 + r) / growth if growth != 0 else 0.0
        want = tg[t - 1]
        diff = abs(want - drifted) if np.isfinite(want) else 0.0
        if diff > 1e-12 and diff >= band:
            equity[t] *= 1.0 - diff * cost
            held[t] = want
            last_target[t] = want
            trades += 1
        else:
            held[t] = drifted
            last_target[t] = last_target[t - 1]
    return equity, held, trades, last_target


def simulate(prices: np.ndarray, targets: np.ndarray, band: float, cost: float) -> Tuple[np.ndarray, np.ndarray, int]:
    """Equity (starts at 1.0), held weight after each close's trade, and the number of trades.

    targets[t] is decided at close t and filled at close t+1, when the weight (drifted by
    the bar's return; cash earns nothing) is moved to it if they differ by at least `band`.
    Cost is `cost` per unit of weight traded, charged on equity. A NaN target means no
    instruction and the position is left alone. targets[-1] is never filled.
    """
    equity, held, trades, _ = _simulate(prices, targets, band, cost)
    return equity, held, trades


def held_targets(prices: np.ndarray, targets: np.ndarray, band: float, cost: float) -> np.ndarray:
    """Per bar, the target the simulator last traded to (constant between rebalances)."""
    return _simulate(prices, targets, band, cost)[3]


def exposure(held: np.ndarray) -> float:
    """Average weight over the bars that earn a return (held[t-1] earns r[t])."""
    return float(np.mean(np.asarray(held)[:-1]))


def control_for_exposure(
    prices: np.ndarray, target_exposure: float, band: float, cost: float, tol: float = 0.001, iters: int = 60,
) -> Tuple[float, np.ndarray]:
    """Constant target c, through the same simulator and band, whose realized exposure matches.

    Bisection on c in [0, 1], then, if that stalls above `tol`, a fine scan around the
    bracket keeping the closest c: with a wide band, realized exposure jumps in c because
    the rebalance dates change discretely. Returns (c, held weights).
    """
    def held_for(x: float) -> np.ndarray:
        return simulate(prices, np.full(len(prices), x), band, cost)[1]

    lo, hi = 0.0, 1.0
    best_c, best_held, best_gap = 1.0, held_for(1.0), np.inf
    for _ in range(iters):
        c = 0.5 * (lo + hi)
        held = held_for(c)
        gap = exposure(held) - target_exposure
        if abs(gap) < best_gap:
            best_c, best_held, best_gap = c, held, abs(gap)
        if abs(gap) <= tol:
            return c, held
        lo, hi = (lo, c) if gap > 0 else (c, hi)
    for c in np.clip(np.arange(best_c - 0.05, best_c + 0.05, 0.0005), 0.0, 1.0):
        held = held_for(float(c))
        gap = abs(exposure(held) - target_exposure)
        if gap < best_gap:
            best_c, best_held, best_gap = float(c), held, gap
        if gap <= tol:
            break
    return best_c, best_held

# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def sharpe(returns: np.ndarray) -> float:
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    sd = r.std()
    return float(r.mean() / sd * np.sqrt(BARS_PER_YEAR)) if len(r) > 1 and sd > 1e-12 else 0.0


def pooled_sharpe_diff(var: Mapping[str, pd.Series], ctl: Mapping[str, pd.Series]) -> float:
    """Mean over tickers of Sharpe(variant) - Sharpe(control), each on its own dates."""
    return float(np.mean([sharpe(var[k].to_numpy()) - sharpe(ctl[k].to_numpy()) for k in var]))


def block_bootstrap_sharpe_diff(
    var: Mapping[str, pd.Series], ctl: Mapping[str, pd.Series], block: int = 21, n_boot: int = 2000, seed: int = 0,
) -> Tuple[float, float, float, np.ndarray]:
    """(point, 2.5%, 97.5%, samples) of the pooled Sharpe difference.

    Moving-block bootstrap over the union calendar of all tickers: each replicate draws
    the same dates for every ticker (keeping cross-sectional correlation); a ticker
    contributes only the drawn dates on which it has data.
    """
    dates = sorted(set().union(*[s.index for s in var.values()]))
    idx = pd.DatetimeIndex(dates)
    V = {k: var[k].reindex(idx).to_numpy() for k in var}
    C = {k: ctl[k].reindex(idx).to_numpy() for k in var}
    T = len(idx)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(T / block))
    samples = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, T - block + 1, size=n_blocks)
        pos = (starts[:, None] + np.arange(block)[None, :]).ravel()[:T]
        samples[b] = np.mean([sharpe(V[k][pos]) - sharpe(C[k][pos]) for k in var])
    point = pooled_sharpe_diff(var, ctl)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return point, float(lo), float(hi), samples
