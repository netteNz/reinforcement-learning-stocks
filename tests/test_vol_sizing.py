"""Volatility sizing (src/vol_sizing.py): no look-ahead, bounds, control matching, simulator."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.vol_sizing import (  # noqa: E402
    FORECASTS, control_for_exposure, exposure, forecast_har, simple_returns, simulate, target_weights,
)

N = 900


def _prices(seed: int = 0, n: int = N) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Regime-switching volatility so the forecasts actually move.
    vol = np.where((np.arange(n) // 120) % 2 == 0, 0.01, 0.03)
    return 100.0 * np.exp(np.cumsum(rng.normal(0.0003, vol)))


def _weights(prices: np.ndarray, name: str) -> np.ndarray:
    return target_weights(FORECASTS[name](simple_returns(prices)))


@pytest.mark.parametrize("name", sorted(FORECASTS))
@pytest.mark.parametrize("t", [560, 700, 811])
def test_changing_prices_after_t_leaves_weights_up_to_t_unchanged(name, t):
    base = _prices()
    bumped = base.copy()
    rng = np.random.default_rng(99)
    bumped[t + 1:] *= np.exp(np.cumsum(rng.normal(0.0, 0.05, N - t - 1)))  # violent new path after t

    f0 = FORECASTS[name](simple_returns(base))
    f1 = FORECASTS[name](simple_returns(bumped))
    w0, w1 = target_weights(f0), target_weights(f1)

    np.testing.assert_array_equal(f0[: t + 1], f1[: t + 1])
    np.testing.assert_array_equal(w0[: t + 1], w1[: t + 1])
    # The test must bite: the perturbation does change what comes after t.
    assert not np.allclose(np.nan_to_num(f0[t + 1:]), np.nan_to_num(f1[t + 1:]))
    assert np.isfinite(w0[t]), "t must be past the warm-up for this test to mean anything"


def test_simulator_up_to_t_ignores_prices_after_t():
    base = _prices(1)
    t = 600
    bumped = base.copy()
    bumped[t + 1:] *= 1.7
    targets = _weights(base, "ewma")
    e0, h0, _ = simulate(base, targets, band=0.05, cost=0.001)
    e1, h1, _ = simulate(bumped, targets, band=0.05, cost=0.001)
    np.testing.assert_array_equal(e0[: t + 1], e1[: t + 1])
    np.testing.assert_array_equal(h0[: t + 1], h1[: t + 1])


def test_weight_decided_at_t_first_earns_return_from_t_plus_1_to_t_plus_2():
    prices = np.array([100.0, 100.0, 100.0, 110.0, 121.0, 121.0, 121.0])
    k = 1
    targets = np.zeros(len(prices))
    targets[k] = 1.0  # decided at close 1, filled at close 2, exited (target 0 at 2) at close 3
    equity, held, _ = simulate(prices, targets, band=0.0, cost=0.0)
    # Held from close 2 to close 3: earns prices[3]/prices[2] - 1 = +10%, nothing else.
    np.testing.assert_allclose(equity, [1.0, 1.0, 1.0, 1.1, 1.1, 1.1, 1.1])
    assert held[k] == 0.0 and held[k + 1] == 1.0


def test_hard_spike_at_t_plus_1_cannot_affect_the_weight_held_into_it():
    prices = _prices(2)
    t = 650
    spiked = prices.copy()
    spiked[t + 1] *= 1.5
    for name in FORECASTS:
        a, b = _weights(prices, name), _weights(spiked, name)
        assert a[t] == b[t]  # the weight that earns r[t+1 -> t+2] was fixed before the spike
        assert a[t + 1] != b[t + 1]  # and the spike is seen one bar later


@pytest.mark.parametrize("name", sorted(FORECASTS))
@pytest.mark.parametrize("scale", [1.0, 0.8])
def test_weights_stay_in_unit_interval(name, scale):
    w = target_weights(FORECASTS[name](simple_returns(_prices(3))), scale=scale)
    finite = w[np.isfinite(w)]
    assert len(finite) > 200
    assert finite.min() >= 0.0 and finite.max() <= 1.0


def test_target_weights_warm_up_is_252_forecasts():
    f = np.full(400, 0.02)
    f[:10] = np.nan
    w = target_weights(f)
    # Median of the 252 forecasts strictly before bar t: first defined at bar 10 + 252.
    assert np.isnan(w[: 10 + 252]).all() and np.isfinite(w[10 + 252:]).all()


@pytest.mark.parametrize("band", [0.05, 0.10])
def test_control_matches_variant_realized_exposure(band):
    prices = _prices(4)
    w = _weights(prices, "realized")
    start = int(np.argmax(np.isfinite(w)))
    p, tw = prices[start:], w[start:]
    _, h_var, _ = simulate(p, tw, band=band, cost=0.00115)
    c, h_ctl = control_for_exposure(p, exposure(h_var), band=band, cost=0.00115)
    assert 0.0 < c <= 1.0
    assert abs(exposure(h_ctl) - exposure(h_var)) <= 0.005


def test_zero_cost_zero_band_full_weight_equals_price_series():
    prices = _prices(5, 300)
    equity, held, trades = simulate(prices, np.ones(len(prices)), band=0.0, cost=0.0)
    # Decide at close 0, fill at close 1, then ride the price.
    np.testing.assert_allclose(equity[1:], prices[1:] / prices[1], rtol=1e-12)
    assert equity[0] == 1.0 and held[0] == 0.0 and np.all(held[1:] == 1.0)
    assert trades == 1


def test_cost_is_charged_per_unit_turnover():
    prices = np.full(5, 50.0)
    equity, _, trades = simulate(prices, np.array([0.5, 0.5, 0.0, 0.0, 0.0]), band=0.0, cost=0.01)
    # Buy 0.5 at close 1 (cost 0.005), sell 0.5 at close 3 (cost 0.005 * equity).
    assert trades == 2
    assert equity[-1] == pytest.approx((1 - 0.005) * (1 - 0.005))


def test_har_needs_its_warm_up_and_is_positive():
    f = forecast_har(simple_returns(_prices(6)))
    finite = f[np.isfinite(f)]
    assert np.isnan(f[:274]).all() and len(finite) > 500 and finite.min() > 0
