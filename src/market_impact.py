"""Pure Almgren-Chriss market impact cost model.

Phase A of the AC cost model rollout (see CONTEXT_MAP.md): a standalone,
env-decoupled implementation of the permanent/temporary impact + half-spread
cost decomposition, plus the exponential decay of permanent impact.
Nothing here is wired into PositionManager/TradingEnv yet.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ImpactCost:
    permanent_impact: float
    temporary_impact: float
    spread_cost: float

    @property
    def total_cost(self) -> float:
        return self.permanent_impact + self.temporary_impact + self.spread_cost


def almgren_chriss_cost(
    trade_shares: float,
    price: float,
    adv: float,
    sigma: float,
    alpha: float,
    beta: float,
    epsilon: float,
) -> ImpactCost:
    """Decompose the cost of one trade into permanent, temporary, and spread components.

    trade_shares: signed or unsigned share count for this trade (only magnitude is used).
    price: execution reference price (pre-impact).
    adv: average daily volume (shares) — the liquidity denominator for participation rate.
    sigma: relative volatility over the same window as adv (e.g. RelATR).
    alpha, beta: permanent/temporary impact coefficients.
    epsilon: half-spread rate.

    Returns zero-cost components when adv <= 0 or trade_shares == 0, so callers
    don't need to special-case illiquid/no-trade bars.
    """
    abs_shares = abs(trade_shares)
    if abs_shares == 0.0 or adv <= 0.0 or price <= 0.0:
        return ImpactCost(0.0, 0.0, 0.0)

    participation_rate = abs_shares / adv
    notional = abs_shares * price

    permanent_impact = 0.5 * alpha * sigma * participation_rate * notional
    temporary_impact = beta * sigma * participation_rate * notional
    spread_cost = epsilon * notional

    return ImpactCost(permanent_impact=permanent_impact, temporary_impact=temporary_impact, spread_cost=spread_cost)


def halflife_to_decay_rate(halflife_bars: float) -> float:
    """Convert a half-life (in bars) to the per-bar decay fraction lambda in ΔP_t = ΔP_{t-1}(1-lambda)."""
    if halflife_bars <= 0:
        raise ValueError("halflife_bars must be positive")
    return 1.0 - math.pow(0.5, 1.0 / halflife_bars)


@dataclass
class PermanentImpactTracker:
    """Tracks a persisting price-level offset from permanent impact, decaying it each bar.

    Must be reset() at episode boundaries — decay state carrying across episodes
    would leak one episode's trading history into the next episode's prices.
    """
    decay_rate: float
    offset: float = 0.0

    def apply(self, permanent_impact_price_delta: float) -> None:
        self.offset += permanent_impact_price_delta

    def decay(self) -> float:
        self.offset *= (1.0 - self.decay_rate)
        return self.offset

    def reset(self) -> None:
        self.offset = 0.0
