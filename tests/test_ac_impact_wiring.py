"""Phase B wiring tests: AC impact costs inside PositionManager/TradingEnv.

Complements test_position_manager_cost.py (which tests src/market_impact.py in
isolation). These tests verify the integration: that impact_alpha=impact_beta=0.0
(the default) leaves PositionManager/TradingEnv byte-identical to pre-AC behavior,
that a nonzero AC config actually changes execution price and net worth, that ADV
lookback uses T-1 data (not current-bar volume), and that impact state resets per
episode. See CONTEXT_MAP.md Scope Phasing / Phase B.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.trading_env import PositionManager, TradingEnv


def _make_ac_frame(n: int = 30) -> pd.DataFrame:
    close = np.full(n, 100.0)
    return pd.DataFrame(
        {
            "Date": pd.date_range("2024-01-01", periods=n, freq="D"),
            "Open": close, "High": close, "Low": close, "Close": close,
            "RawClose": close,
            "Volume": np.zeros(n),
            "RawVolume": np.full(n, 100_000.0),
            "RelATR": np.full(n, 0.02),
        }
    )


def test_position_manager_default_matches_pre_ac_execution_price():
    pm_old = PositionManager(initial_balance=10_000, transaction_cost_rate=0.001, trade_penalty=0.05, spread_bps=1.0, slippage_bps=1.0)
    pm_new = PositionManager(initial_balance=10_000, transaction_cost_rate=0.001, trade_penalty=0.05, spread_bps=1.0, slippage_bps=1.0)

    result_old = pm_old.step(1.0, 100.0)
    result_new = pm_new.step(1.0, 100.0, adv=100_000.0, sigma=0.02)

    assert result_old[:8] == result_new[:8]
    # permanent/temporary impact are AC-only components and must be zero when disabled;
    # price_impact_cost (index 10) is NOT asserted zero here -- it also captures the
    # pre-existing flat spread_bps/slippage_bps cost, which is nonzero in this fixture.
    assert result_new[8] == 0.0 and result_new[9] == 0.0


def test_nonzero_impact_alpha_raises_execution_price_on_buy():
    pm_flat = PositionManager(initial_balance=10_000, transaction_cost_rate=0.0, trade_penalty=0.0)
    pm_ac = PositionManager(initial_balance=10_000, transaction_cost_rate=0.0, trade_penalty=0.0, impact_alpha=0.5, impact_beta=0.5)

    _, _, _, _, price_flat, *_ = pm_flat.step(1.0, 100.0)
    _, _, _, _, price_ac, _, _, _, permanent, temporary, price_impact_cost, _ = pm_ac.step(1.0, 100.0, adv=100_000.0, sigma=0.02)

    assert price_ac > price_flat
    assert permanent > 0.0
    assert temporary > 0.0
    assert price_impact_cost > 0.0


def test_impact_disabled_ignores_adv_sigma_arguments():
    pm = PositionManager(initial_balance=10_000, transaction_cost_rate=0.0, trade_penalty=0.0)
    result = pm.step(1.0, 100.0, adv=0.0, sigma=999.0)
    assert result[8] == 0.0 and result[9] == 0.0


def test_zero_adv_skips_ac_cost_even_when_enabled():
    pm = PositionManager(initial_balance=10_000, transaction_cost_rate=0.0, trade_penalty=0.0, impact_alpha=0.5, impact_beta=0.5)
    result = pm.step(1.0, 100.0, adv=0.0, sigma=0.02)
    assert result[8] == 0.0 and result[9] == 0.0


def test_permanent_impact_persists_and_decays_across_bars():
    pm = PositionManager(initial_balance=10_000, transaction_cost_rate=0.0, trade_penalty=0.0, impact_alpha=0.5, impact_beta=0.0, impact_decay_halflife=5.0)
    pm.step(1.0, 100.0, adv=100_000.0, sigma=0.02)
    offset_after_trade = pm._impact_tracker.offset
    assert offset_after_trade > 0.0

    pm.step(1.0, 100.0, adv=100_000.0, sigma=0.02)
    assert 0.0 < pm._impact_tracker.offset < offset_after_trade


def test_reset_clears_impact_tracker():
    pm = PositionManager(initial_balance=10_000, transaction_cost_rate=0.0, trade_penalty=0.0, impact_alpha=0.5, impact_beta=0.0)
    pm.step(1.0, 100.0, adv=100_000.0, sigma=0.02)
    assert pm._impact_tracker.offset > 0.0

    pm.reset()
    assert pm._impact_tracker.offset == 0.0


def test_trading_env_requires_raw_volume_when_impact_enabled():
    df = _make_ac_frame().drop(columns=["RawVolume"])
    with pytest.raises(ValueError, match="RawVolume"):
        TradingEnv(df=df, transaction_cost_rate=0.0, trade_penalty=0.0, impact_alpha=0.5)


def test_trading_env_requires_rel_atr_when_impact_enabled():
    df = _make_ac_frame().drop(columns=["RelATR"])
    with pytest.raises(ValueError, match="RelATR"):
        TradingEnv(df=df, transaction_cost_rate=0.0, trade_penalty=0.0, impact_alpha=0.5)


def test_trading_env_impact_disabled_by_default_no_raise_without_raw_volume():
    df = _make_ac_frame().drop(columns=["RawVolume", "RelATR"])
    TradingEnv(df=df, transaction_cost_rate=0.0, trade_penalty=0.0)


def test_adv_uses_trailing_window_not_current_bar():
    df = _make_ac_frame(n=10)
    df.loc[5, "RawVolume"] = 999_999_999.0
    env = TradingEnv(
        df=df, transaction_cost_rate=0.0, trade_penalty=0.0,
        impact_alpha=0.5, impact_beta=0.5, adv_window=3,
        execution_mode="same_bar",
    )
    env.reset()
    env.current_step = 5
    adv_at_bar_5 = env._adv_series.iloc[5]
    assert adv_at_bar_5 == 100_000.0


def test_reward_ignore_transaction_cost_neutralizes_price_impact():
    df = _make_ac_frame()
    env = TradingEnv(
        df=df, transaction_cost_rate=0.001, trade_penalty=0.05,
        impact_alpha=0.5, impact_beta=0.5, execution_mode="same_bar",
        reward_ignore_transaction_cost=True, reward_return_scale=1.0,
        reward_pnl_scale=0.0, reward_direction_scale=0.0, reward_hold_penalty_scale=0.0,
        reward_drawdown_penalty_scale=0.0, reward_action_bonus_scale=0.0,
        reward_turnover_penalty_scale=0.0,
    )
    env.reset()
    # Bar 0's trailing ADV is intentionally NaN (no prior bar to average) and AC cost is
    # skipped there by design -- step once with no trade first so the asserted trade
    # lands on bar 1, where the trailing ADV window is populated.
    env.step(0.0)
    _, _, _, _, info = env.step(1.0)
    assert info["execution_price_impact_cost"] > 0.0
    # All reward-shaping scales except reward_return_scale are zeroed above, and the
    # fixture's price never moves -- so if the price-impact cost is fully neutralized,
    # the only remaining reward contribution (return_scale * reward_portfolio_return)
    # collapses to zero. A nonzero result here would mean the add-back missed some cost.
    assert info["reward_total"] == pytest.approx(0.0, abs=1e-9)
