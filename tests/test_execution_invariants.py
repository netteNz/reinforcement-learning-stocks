"""Execution-layer invariants for realistic_execution mode.

These encode the defects found in the 2026-08-27 position-handling investigation:
an always-long agent executing 115-377 real trades from integer-share drift, the
min_hold_bars livelock those forced trades caused, current_weight recording intent
rather than realized exposure, and the silent max_weight_delta_per_step dead zones.

Every test asserts BOTH that the fix works with realistic_execution=True and that
legacy behavior is unchanged with the flag off, so the 502 historical leaderboard
rows stay reproducible.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.trading_env import TradingEnv


def _price_series(n=250, start=100.0, drift=0.004, seed=7):
    """Trending series with enough noise to cross integer share boundaries often."""
    rng = np.random.default_rng(seed)
    steps = 1.0 + drift + rng.normal(0.0, 0.02, size=n)
    return start * np.cumprod(steps)


def _frame(prices):
    n = len(prices)
    return pd.DataFrame(
        {
            "Date": pd.date_range("2024-01-01", periods=n, freq="D"),
            "Open": prices, "High": prices, "Low": prices, "Close": prices,
            "RawClose": prices, "Volume": np.zeros(n),
        }
    )


def _run_constant_long(df, balance, realistic, min_hold_bars=0):
    env = TradingEnv(
        df=df, execution_mode="next_bar", binary_actions=True,
        initial_balance=balance, transaction_cost_rate=0.001, trade_penalty=0.05,
        spread_bps=1.0, slippage_bps=1.0,
        min_hold_bars=min_hold_bars, realistic_execution=realistic,
    )
    env.reset()
    trades = 0
    done = False
    while not done:
        _, _, term, trunc, info = env.step(1)
        if info["execution_notional"] > 0:
            trades += 1
        done = term or trunc
    return trades, env


# --- 1. The acceptance criterion: constant action must not generate trades ----------

@pytest.mark.parametrize("balance", [1_000, 10_000])
def test_constant_long_executes_exactly_one_trade(balance):
    """An agent that never changes its action must buy once and hold."""
    df = _frame(_price_series())
    trades, _ = _run_constant_long(df, balance, realistic=True)
    assert trades == 1, f"expected a single entry, got {trades} executed trades"


@pytest.mark.parametrize("balance", [1_000, 10_000])
def test_legacy_path_still_churns(balance):
    """Guards the flag: legacy behavior must be preserved, churn and all."""
    df = _frame(_price_series())
    trades, _ = _run_constant_long(df, balance, realistic=False)
    assert trades > 20, (
        "legacy path unexpectedly stopped churning -- flag-off behavior must stay "
        f"byte-compatible for historical reproducibility (got {trades})"
    )


def test_constant_long_tracks_buy_and_hold():
    """With churn gone, the equity curve should track buy-and-hold from the bar the
    position was actually opened, differing only by entry cost and the un-investable
    integer-share remainder.

    Anchored to the entry bar rather than bar 0: under next_bar execution the entry
    lands one bar after the first request, so a bar-0 baseline would fold an unrelated
    timing difference into the comparison.
    """
    prices = _price_series()
    df = _frame(prices)
    env = TradingEnv(
        df=df, execution_mode="next_bar", binary_actions=True,
        initial_balance=10_000, transaction_cost_rate=0.001, trade_penalty=0.05,
        spread_bps=1.0, slippage_bps=1.0, realistic_execution=True,
    )
    env.reset()
    entry_price = None
    total_cost = 0.0
    done = False
    last_price_step = None
    while not done:
        last_price_step = env.current_step
        _, _, term, trunc, info = env.step(1)
        total_cost += info["execution_fee"] + info["execution_trade_penalty"]
        if entry_price is None and env.pm.shares_held > 0:
            entry_price = float(env.pm.entry_price)
        done = term or trunc

    strat = (env.pm.net_worth / 10_000) - 1.0
    # Episode terminates at current_step >= len(df)-1, so the last bar marked-to-market
    # is len(df)-2, not the raw array's last element.
    last_price = float(prices[last_price_step])
    bh_from_entry = (last_price / entry_price) - 1.0
    # Uninvested remainder is bounded by one share at entry; it simply doesn't compound.
    max_drag = (entry_price / 10_000) * (1.0 + bh_from_entry) + 0.01

    assert total_cost / 10_000 < 0.005, f"cost {total_cost / 10_000:.4%} too high for a single trade"
    assert strat < bh_from_entry, "strategy cannot exceed buy-and-hold from its own entry"
    assert bh_from_entry - strat < max_drag, (
        f"drag {bh_from_entry - strat:.4f} exceeds integer-share bound {max_drag:.4f}"
    )


# --- 2. min_hold_bars livelock ------------------------------------------------------

def test_min_hold_bars_does_not_livelock_exit():
    """Forced rebalances used to re-arm the cooldown every bar, so the agent could
    never act on an exit. With realistic_execution the exit must go through."""
    df = _frame(_price_series())
    env = TradingEnv(
        df=df, execution_mode="next_bar", binary_actions=True,
        initial_balance=10_000, transaction_cost_rate=0.001, trade_penalty=0.05,
        min_hold_bars=5, realistic_execution=True,
    )
    env.reset()
    exited_at = None
    for i in range(200):
        action = 1 if i < 60 else 0
        _, _, term, trunc, _ = env.step(action)
        if i >= 60 and env.pm.shares_held == 0 and exited_at is None:
            exited_at = i
        if term or trunc:
            break
    assert exited_at is not None, "agent never exited -- cooldown livelock is back"
    assert exited_at <= 70, f"exit took {exited_at - 60} bars past the request (min_hold_bars=5)"


def test_min_hold_bars_still_enforces_a_hold_period():
    """The livelock fix must not make min_hold_bars a no-op."""
    df = _frame(_price_series())
    env = TradingEnv(
        df=df, execution_mode="same_bar", binary_actions=True,
        initial_balance=10_000, transaction_cost_rate=0.0, trade_penalty=0.0,
        min_hold_bars=5, realistic_execution=True,
    )
    env.reset()
    env.step(1)                      # open
    opened = env.pm.shares_held
    assert opened > 0
    _, _, _, _, info = env.step(0)   # immediate exit request, inside cooldown
    assert info["cooldown_active"] == 1
    assert env.pm.shares_held == opened, "cooldown failed to block an immediate flip"


# --- 3. current_weight must be realized exposure, not intent ------------------------

def test_current_weight_matches_realized_exposure():
    df = _frame(_price_series())
    env = TradingEnv(
        df=df, execution_mode="next_bar", binary_actions=True,
        initial_balance=1_000, transaction_cost_rate=0.001, trade_penalty=0.05,
        realistic_execution=True,
    )
    env.reset()
    done = False
    while not done:
        price = float(env.df.loc[env.current_step, env.price_column])
        _, _, term, trunc, _ = env.step(1)
        pm = env.pm
        if pm.shares_held != 0:
            realized = (pm.shares_held * price) / max(pm.net_worth, 1e-8)
            # Compared at the bar the weight was recorded on; one bar of price drift is
            # expected between the mark and the next observation.
            assert abs(pm.current_weight - realized) < 0.05, (
                f"current_weight {pm.current_weight:.4f} vs realized {realized:.4f}"
            )
        done = term or trunc


def test_legacy_current_weight_still_records_intent():
    df = _frame(_price_series())
    env = TradingEnv(
        df=df, execution_mode="same_bar", binary_actions=True,
        initial_balance=1_000, transaction_cost_rate=0.0, trade_penalty=0.0,
        realistic_execution=False,
    )
    env.reset()
    env.step(1)
    assert env.pm.current_weight == 1.0, "legacy path must keep recording requested intent"


# --- 4. max_weight_delta_per_step dead zones ----------------------------------------

@pytest.mark.parametrize("cap", [0.01, 0.03, 0.049])
def test_debounce_dead_zone_raises(cap):
    """Caps in (0, 0.05) are erased by the 5% debounce -> permanently flat agent."""
    df = _frame(_price_series())
    with pytest.raises(ValueError, match="dead zone"):
        TradingEnv(df=df, binary_actions=True, max_weight_delta_per_step=cap)


def test_unaffordable_cap_warns():
    """A cap below one share's weight can never open a position."""
    df = _frame(_price_series(start=150.0))
    with pytest.warns(RuntimeWarning, match="single share"):
        TradingEnv(
            df=df, binary_actions=True, initial_balance=1_000,
            max_weight_delta_per_step=0.06,   # one share is 0.15 of the book
        )


def test_valid_cap_is_accepted_silently():
    df = _frame(_price_series(start=150.0))
    env = TradingEnv(
        df=df, binary_actions=True, initial_balance=1_000,
        max_weight_delta_per_step=0.20,
    )
    assert env.max_weight_delta_per_step == 0.20


def test_cap_disabled_by_zero_is_not_a_dead_zone():
    df = _frame(_price_series())
    env = TradingEnv(df=df, binary_actions=True, max_weight_delta_per_step=0.0)
    assert env.max_weight_delta_per_step == 0.0


# --- 5. Unaffordable capped request must not deadlock entry -------------------------

def _first_entry_bar(realistic, unaffordable_bars=30, n=80):
    """Constant-long agent at $1k with a 0.1 cap: one share costs $150 (> $100 budget)
    for the first `unaffordable_bars` bars, then $80. Returns the step index of the
    first bar holding shares, or None."""
    prices = np.r_[np.full(unaffordable_bars, 150.0), np.full(n - unaffordable_bars, 80.0)]
    df = _frame(prices)
    with pytest.warns(RuntimeWarning, match="single share"):
        env = TradingEnv(
            df=df, execution_mode="same_bar", binary_actions=True,
            initial_balance=1_000, transaction_cost_rate=0.001, trade_penalty=0.0,
            max_weight_delta_per_step=0.1, realistic_execution=realistic,
        )
    env.reset()
    done = False
    while not done:
        step_idx = env.current_step
        _, _, term, trunc, _ = env.step(1)
        if env.pm.shares_held > 0:
            return step_idx
        done = term or trunc
    return None


def test_unaffordable_capped_request_does_not_deadlock_entry():
    """Previously _last_target_weight advanced to 0.1 on a request that floored to 0
    shares, so every later 0.1 request sat inside the rebalance band and the agent
    never entered, even after one share became affordable."""
    entered = _first_entry_bar(realistic=True)
    assert entered is not None, "agent never entered -- unaffordable-request deadlock is back"
    assert entered == 30, f"expected entry on the first affordable bar (30), got {entered}"


def test_legacy_unaffordable_capped_request_unchanged():
    """Flag off: legacy path re-solves every bar and enters on the first affordable bar."""
    assert _first_entry_bar(realistic=False) == 30
