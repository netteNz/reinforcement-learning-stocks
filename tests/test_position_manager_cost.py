"""Phase A tests for the standalone Almgren-Chriss cost model (src/market_impact.py).

Not wired into PositionManager yet — see CONTEXT_MAP.md Scope Phasing.
"""
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.market_impact import almgren_chriss_cost, halflife_to_decay_rate, PermanentImpactTracker


def test_zero_cost_path_when_alpha_beta_epsilon_are_zero():
    cost = almgren_chriss_cost(
        trade_shares=1000, price=50.0, adv=100_000, sigma=0.02,
        alpha=0.0, beta=0.0, epsilon=0.0,
    )
    assert cost.permanent_impact == 0.0
    assert cost.temporary_impact == 0.0
    assert cost.spread_cost == 0.0
    assert cost.total_cost == 0.0


def test_zero_shares_produces_zero_cost():
    cost = almgren_chriss_cost(
        trade_shares=0, price=50.0, adv=100_000, sigma=0.02,
        alpha=0.1, beta=0.1, epsilon=0.0005,
    )
    assert cost.total_cost == 0.0


def test_non_positive_adv_produces_zero_cost_rather_than_dividing_by_zero():
    cost = almgren_chriss_cost(
        trade_shares=1000, price=50.0, adv=0.0, sigma=0.02,
        alpha=0.1, beta=0.1, epsilon=0.0005,
    )
    assert cost.total_cost == 0.0


def test_minimum_participation_rate_scales_cost_down():
    small = almgren_chriss_cost(
        trade_shares=10, price=50.0, adv=1_000_000, sigma=0.02,
        alpha=0.1, beta=0.1, epsilon=0.0,
    )
    large = almgren_chriss_cost(
        trade_shares=500_000, price=50.0, adv=1_000_000, sigma=0.02,
        alpha=0.1, beta=0.1, epsilon=0.0,
    )
    assert small.total_cost < large.total_cost
    assert small.permanent_impact < large.permanent_impact
    assert small.temporary_impact < large.temporary_impact


def test_maximum_participation_rate_trade_equals_full_adv():
    cost = almgren_chriss_cost(
        trade_shares=100_000, price=50.0, adv=100_000, sigma=0.02,
        alpha=0.1, beta=0.1, epsilon=0.0005,
    )
    notional = 100_000 * 50.0
    assert cost.permanent_impact == pytest.approx(0.5 * 0.1 * 0.02 * 1.0 * notional)
    assert cost.temporary_impact == pytest.approx(0.1 * 0.02 * 1.0 * notional)
    assert cost.spread_cost == pytest.approx(0.0005 * notional)


def test_cost_depends_only_on_trade_magnitude_not_sign():
    buy = almgren_chriss_cost(trade_shares=1000, price=50.0, adv=100_000, sigma=0.02, alpha=0.1, beta=0.1, epsilon=0.0005)
    sell = almgren_chriss_cost(trade_shares=-1000, price=50.0, adv=100_000, sigma=0.02, alpha=0.1, beta=0.1, epsilon=0.0005)
    assert buy.total_cost == sell.total_cost


def test_halflife_to_decay_rate_five_day_reference():
    lam = halflife_to_decay_rate(5)
    remaining = (1.0 - lam) ** 5
    assert remaining == pytest.approx(0.5, rel=1e-9)


def test_halflife_to_decay_rate_rejects_non_positive_input():
    with pytest.raises(ValueError):
        halflife_to_decay_rate(0)


def test_permanent_impact_tracker_decays_toward_zero():
    lam = halflife_to_decay_rate(5)
    tracker = PermanentImpactTracker(decay_rate=lam)
    tracker.apply(1.0)

    for _ in range(5):
        tracker.decay()
    assert tracker.offset == pytest.approx(0.5, rel=1e-9)

    for _ in range(200):
        tracker.decay()
    assert tracker.offset == pytest.approx(0.0, abs=1e-6)


def test_permanent_impact_tracker_accumulates_across_trades():
    tracker = PermanentImpactTracker(decay_rate=halflife_to_decay_rate(5))
    tracker.apply(1.0)
    tracker.decay()
    tracker.apply(2.0)
    assert tracker.offset > 2.0


def test_permanent_impact_tracker_reset_clears_state_at_episode_boundary():
    tracker = PermanentImpactTracker(decay_rate=halflife_to_decay_rate(5))
    tracker.apply(5.0)
    tracker.decay()
    assert tracker.offset != 0.0

    tracker.reset()
    assert tracker.offset == 0.0

    tracker.decay()
    assert tracker.offset == 0.0
