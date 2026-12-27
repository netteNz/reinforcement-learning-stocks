"""Buy-and-hold baseline computed through TradingEnv (src/baselines.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "scripts"))

from src.baselines import BASELINE_COSTS, buy_and_hold_metrics, buy_and_hold_net_worths, performance_metrics  # noqa: E402


def test_synthetic_rising_series_matches_price_return_net_of_one_trade():
    # p[1] = 100 so $10k buys exactly 100 shares at the next-bar fill (decide bar 0, fill bar 1).
    prices = 99.0 + np.arange(60, dtype=float)
    df = pd.DataFrame({"RawClose": prices})
    initial = 10_000.0

    net_worths, trades = buy_and_hold_net_worths(df, initial)
    m = buy_and_hold_metrics(df, initial)

    shares = 100
    impact = (BASELINE_COSTS["spread_bps"] * 0.5 + BASELINE_COSTS["slippage_bps"]) * 1e-4
    notional = shares * prices[1] * (1.0 + impact)
    cost = (notional - shares * prices[1]) + notional * BASELINE_COSTS["transaction_cost_rate"] + BASELINE_COSTS["trade_penalty"]
    # The env's last marked bar is len-2 (it terminates once current_step reaches len-1).
    expected_return = (prices[-2] / prices[1] - 1.0) - cost / initial

    assert trades == 1
    assert len(net_worths) == len(prices)
    assert net_worths[-1] == pytest.approx(initial * (1.0 + expected_return), rel=1e-12)
    assert m["cumulative_return"] == pytest.approx(round(expected_return, 4), abs=1e-12)
    assert m["trade_count"] == 1 and m["exit_rate"] == 0.0


def test_performance_metrics_drawdown_and_flat_series():
    m = performance_metrics(np.array([100.0, 120.0, 90.0, 110.0]))
    assert m["max_drawdown"] == pytest.approx(-0.25)
    assert m["cumulative_return"] == pytest.approx(0.10)
    assert performance_metrics(np.array([5.0, 5.0, 5.0]))["sharpe"] == 0.0


AMD_CACHE = ROOT_DIR / "data" / "tech_training_data_amd_stationary.parquet"


@pytest.mark.skipif(not AMD_CACHE.exists(), reason="AMD stationary cache not present")
def test_amd_test_split_reproduces_known_buy_and_hold():
    from backtest_exit_rules import _load_data, _split

    _, test_df = _split(_load_data("amd", use_stationary=True, include_news=False))
    m = buy_and_hold_metrics(test_df, initial_balance=10_000)
    assert m["sharpe"] == pytest.approx(1.415, abs=0.001)
    assert m["cumulative_return"] == pytest.approx(2.453, abs=0.001)
    assert m["max_drawdown"] == pytest.approx(-0.4556, abs=0.001)
    assert m["trade_count"] == 1
