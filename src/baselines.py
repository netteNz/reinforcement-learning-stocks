"""Buy-and-hold baseline computed through TradingEnv, and the shared equity-curve metrics.

Exit backtests and promotion reviews compare against the stock's own buy-and-hold under
the same execution model and costs, instead of hardcoded historical numbers.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from src.trading_env import TradingEnv

BARS_PER_YEAR = 252

# Same friction as scripts/backtest_exit_rules.py::_run_one_config (10 bp fee, 1 bp spread,
# 1 bp slippage, $0.05 per trade). No market impact.
BASELINE_COSTS: Dict[str, float] = {
    "transaction_cost_rate": 0.001,
    "trade_penalty": 0.05,
    "spread_bps": 1.0,
    "slippage_bps": 1.0,
}


def performance_metrics(net_worths: np.ndarray) -> Dict[str, float]:
    """Annualized Sharpe (ddof=0, zero risk-free), max drawdown (<= 0) and cumulative return."""
    nw = np.asarray(net_worths, dtype=np.float64)
    cum_return = float((nw[-1] / max(nw[0], 1e-8)) - 1.0)

    returns = np.diff(nw) / np.maximum(nw[:-1], 1e-8)
    if len(returns) > 1 and np.std(returns) > 1e-10:
        sharpe = float(np.mean(returns) / np.std(returns)) * np.sqrt(BARS_PER_YEAR)
    else:
        sharpe = 0.0

    peak = np.maximum.accumulate(nw)
    max_dd = float(np.max((peak - nw) / np.maximum(peak, 1e-8)))
    return {"sharpe": float(sharpe), "max_drawdown": -max_dd, "cumulative_return": cum_return}


def buy_and_hold_net_worths(df: pd.DataFrame, initial_balance: float = 10_000) -> tuple[np.ndarray, int]:
    """Net-worth path of a constant full-long request, plus the number of executed trades.

    The realistic path is used because the legacy path re-trades on share rounding
    (377 trades on AMD's test split at $10k for a constant request, versus 1).
    """
    env = TradingEnv(
        df.reset_index(drop=True),
        initial_balance=initial_balance,
        binary_actions=False,
        long_only=True,
        execution_mode="next_bar",
        realistic_execution=True,
        market_feature_columns=[],
        **BASELINE_COSTS,
    )
    env.reset()
    # Same layout as _run_one_config: initial balance, then net worth after every step.
    net_worths: List[float] = [env.pm.initial_balance]
    trades = 0
    done = False
    while not done:
        # np.float32, not int: a Python int 1 would hit the legacy discrete-action branch.
        _, _, terminated, truncated, info = env.step(np.float32(1.0))
        trades += int(info["execution_notional"] > 0)
        net_worths.append(env.pm.net_worth)
        done = terminated or truncated
    return np.asarray(net_worths, dtype=np.float64), trades


def buy_and_hold_metrics(df: pd.DataFrame, initial_balance: float = 10_000) -> Dict[str, float]:
    """Buy-and-hold metrics on df, rounded like _compute_metrics so equal results compare equal."""
    net_worths, trades = buy_and_hold_net_worths(df, initial_balance)
    m = performance_metrics(net_worths)
    return {
        "sharpe": round(m["sharpe"], 4),
        "max_drawdown": round(m["max_drawdown"], 4),
        "cumulative_return": round(m["cumulative_return"], 4),
        "exit_rate": 0.0,
        "trade_count": trades,
        "initial_balance": float(initial_balance),
    }
