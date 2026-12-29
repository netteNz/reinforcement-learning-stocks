"""Rules, learner and contribution account for experiments/trend_401k_v1, on made-up prices only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from experiments.trend_401k_v1 import strategy as st
from src.fund_backtest import trend_positions


def _market(n: int = 3000, seed: int = 1, start: str = "2000-01-03") -> tuple[pd.Series, pd.Series, pd.Series]:
    dates = pd.bdate_range(start, periods=n)
    stock = pd.Series(np.random.default_rng(seed).normal(0.0003, 0.012, n), index=dates)
    stock.iloc[0] = 0.0
    return stock, pd.Series(0.0001, index=dates), (1.0 + stock).cumprod()


def _cpi(level: float = 100.0) -> pd.Series:
    return pd.Series(level, index=pd.date_range("1990-01-31", "2030-12-31", freq="ME"))


def test_fixed_pair_matches_existing_trend_rule() -> None:
    _, _, level = _market()
    ours = st.pair_position(level, st.FIXED_PAIR).dropna()
    existing = trend_positions(level).loc[ours.index].astype(float)
    pd.testing.assert_series_equal(ours, existing, check_names=False)


@pytest.mark.parametrize("pair", st.PAIRS)
def test_positions_never_use_later_prices(pair: str) -> None:
    _, _, level = _market()
    cut = 1700
    changed = level.copy()
    changed.iloc[cut:] *= np.linspace(1.0, 0.3, len(level) - cut)
    a, b = st.pair_position(level, pair), st.pair_position(changed, pair)
    pd.testing.assert_series_equal(a.iloc[:cut], b.iloc[:cut])


def test_dip_buy_is_not_sold_again_until_signal_resets() -> None:
    dates = pd.bdate_range("2000-01-03", periods=900)
    x = np.r_[np.linspace(100, 150, 400), np.linspace(150, 60, 300), np.full(200, 60.0)]
    pos = st.pair_position(pd.Series(x, index=dates), "drop10/cheaper10").dropna()
    # Sold once near the top, bought 10% lower, then held although the fall continued.
    assert pos.diff().abs().sum() == 2
    assert pos.iloc[-1] == 1.0


def test_round_trip_edge_is_extra_stock_owned() -> None:
    dates = pd.bdate_range("2020-01-01", periods=5)
    stock = pd.Series([0.0, 0.05, -0.20, 0.0, 0.10], index=dates)
    cash = pd.Series(0.001, index=dates)
    trips = st.round_trips(stock, cash, pd.Series([1.0, 0.0, 0.0, 1.0, 1.0], index=dates))
    assert len(trips) == 1
    assert trips.loc[0, "edge"] == pytest.approx(1.001**2 * (1 - st.COST) ** 2 / 0.8 - 1)
    assert bool(trips.loc[0, "win"]) and trips.loc[0, "worst_while_out"] == pytest.approx(-0.20)


def test_edges_explain_the_whole_gap_to_holding() -> None:
    """The counter's edges must multiply up to the rule's final value over holding, or gains are misattributed."""
    stock, cash, level = _market()
    pos = st.pair_position(level, "avg100/halfway")
    pos.iloc[-1] = 1.0  # Close any open trade.
    live = pos.dropna().index
    sleeve = st.sleeve_returns(stock, cash, pos).loc[live[1:]]
    trips = st.round_trips(stock, cash, pos)
    ratio = (1 + sleeve).prod() / (1 + stock.loc[live[1:]]).prod()
    # A trade already open on the first day has a buy but no sale, so one cost is not charged.
    missing_cost = (1 - st.COST) if pos.loc[live[0]] == 0.0 else 1.0
    assert (1 + trips["edge"]).prod() == pytest.approx(ratio * missing_cost, rel=1e-9)


def test_learner_uses_only_earlier_years() -> None:
    stock, cash, level = _market()
    pos = {p: st.pair_position(level, p) for p in st.PAIRS}
    sleeves = {p: st.sleeve_returns(stock, cash, q) for p, q in pos.items()}
    before = st.learn_choices(sleeves, cash, 2005, 2010)
    changed = {p: r.where(r.index < "2008-01-01", -r) for p, r in sleeves.items()}
    after = st.learn_choices(changed, cash, 2005, 2010)
    assert [before[y] for y in range(2005, 2009)] == [after[y] for y in range(2005, 2009)]
    joined = st.stitch(pos, before)
    mask = joined.index.year == 2007
    pd.testing.assert_series_equal(joined[mask], pos[before[2007]][mask], check_names=False)


def test_account_return_ignores_deposits_and_matches_constant_growth() -> None:
    dates = pd.bdate_range("2001-01-31", "2011-01-31")
    zero = pd.Series(0.0, index=dates)
    flat = st.run_account(zero, zero, 0.7, _cpi(), dates[0], dates[-1])
    assert flat.irr == pytest.approx(0.0, abs=1e-3)
    assert flat.max_drawdown == pytest.approx(0.0, abs=2e-3)  # Trading costs only.
    assert flat.final_multiple == pytest.approx(1.0, abs=1e-3)

    grow = pd.Series(1.06 ** (1 / 261) - 1, index=dates)
    assert st.run_account(grow, grow, 0.7, _cpi(), dates[0], dates[-1]).irr == pytest.approx(0.06, abs=1e-3)


def test_account_drop_is_not_hidden_by_deposits() -> None:
    dates = pd.bdate_range("2001-01-31", "2003-01-31")
    stock = pd.Series(0.0, index=dates)
    stock.iloc[40] = -0.5
    acct = st.run_account(stock, pd.Series(0.0, index=dates), 1.0, _cpi(), dates[0], dates[-1])
    assert acct.max_drawdown == pytest.approx(-0.5, abs=1e-3)


def test_yearly_weight_changes_at_december_rebalance() -> None:
    dates = pd.bdate_range("2001-01-31", "2003-01-31")
    stock = pd.Series(0.0, index=dates)
    stock.loc["2002-06-03"] = -0.5
    acct = st.run_account(stock, pd.Series(0.0, index=dates), {2001: 1.0, 2002: 0.4, 2003: 0.4}, _cpi(), dates[0], dates[-1])
    assert acct.max_drawdown == pytest.approx(-0.2, abs=2e-3)


def test_pass_rules() -> None:
    def acct(irr: float, dd: float) -> st.Account:
        return st.Account(irr, dd, dd, 0.1, 1.0, pd.Series(dtype=float))

    assert all(st.beats_plain(acct(0.0731, -0.20), acct(0.07, -0.16)).values())
    assert not st.beats_plain(acct(0.072, -0.20), acct(0.07, -0.16))["return_ok"]
    assert not st.beats_plain(acct(0.08, -0.22), acct(0.07, -0.16))["drop_ok"]
    assert all(st.beats_holding(acct(0.0731, -0.29), acct(0.08, -0.40), 0.7).values())
    assert not st.beats_holding(acct(0.072, -0.31), acct(0.08, -0.40), 0.7)["drop_ok"]
    assert not st.beats_holding(acct(0.072, -0.31), acct(0.08, -0.40), 0.7)["return_ok"]


def test_full_run_on_made_up_markets() -> None:
    from experiments.trend_401k_v1.run import evaluate

    def frame(start: str, end: str, seed: int) -> pd.DataFrame:
        dates = pd.bdate_range(start, end)
        rng = np.random.default_rng(seed)
        return pd.DataFrame({"stock": rng.normal(0.0004, 0.01, len(dates)), "bonds": 0.00015, "cash": 0.0001}, index=dates)

    cpi = pd.Series(1.0, index=pd.date_range("1926-01-31", "2026-12-31", freq="ME"))
    ticks: list[str] = []
    out = evaluate(frame("1926-07-01", "2026-10-30", 1), {"A": frame("1990-01-02", "2026-10-30", 2)}, cpi, ticks.append)
    table = out["comparisons"]
    assert len(ticks) == len(st.PAIRS) + 1 + 2 + 1
    assert set(table["market"]) == {"US older", "US recent", "A"} and len(table) == 2 * 3 * 2 * 2
    assert table[["rule_irr", "other_irr", "rule_drop", "other_drop"]].notna().all().all()
    assert out["choices"]["year"].tolist() == list(range(1947, 2027))
    assert (table["hindsight_stocks"].dropna() <= 1.0).all()
    assert set(out["windows"]["rule"]) == {"fixed", "learned"}
    assert {"rule_irr", "plain_irr", "held_irr"} <= set(out["windows"].columns)


def test_monthly_tbill_return_is_preserved() -> None:
    pytest.importorskip("rich")
    from experiments.trend_401k_v1.data import monthly_to_daily

    dates = pd.bdate_range("2001-01-01", "2001-03-30")
    monthly = pd.Series([0.004, 0.003, 0.002], index=pd.period_range("2001-01", periods=3, freq="M"))
    got = (1 + monthly_to_daily(monthly, dates)).groupby(dates.to_period("M")).prod() - 1
    np.testing.assert_allclose(got.to_numpy(), monthly.to_numpy(), atol=1e-12)
