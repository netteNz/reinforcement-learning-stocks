"""Fund backtests (src/fund_backtest.py): splice, cash, mix simulator, metrics, rolling windows,
trend timing / no look-ahead, taxable simulator. Synthetic data only; no network, no data/funds/."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.fund_backtest import (  # noqa: E402
    calendar_year_returns, cash_returns, episode_drawdown, last_complete_month_end, longest_underwater_days,
    metrics, overlap_stats, rolling_window_sharpes, simulate_mix, simulate_mix_path, simulate_taxable, splice,
    to_monthly, trend_positions,
)


def _frame(dates: pd.DatetimeIndex, close: np.ndarray, adj: np.ndarray | None = None,
           div: np.ndarray | None = None) -> pd.DataFrame:
    return pd.DataFrame({
        "Date": dates, "Close": close,
        "Adj Close": close if adj is None else adj,
        "Dividends": np.zeros(len(dates)) if div is None else div,
    })


def _ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s)

# ---------------------------------------------------------------------------
# Splice and overlap
# ---------------------------------------------------------------------------

def test_splice_takes_fund_through_etf_first_date_then_etf():
    fd = pd.bdate_range("2020-01-01", "2020-01-31")
    ed = fd[fd >= "2020-01-15"]
    fund = _frame(fd, 100 * 1.01 ** np.arange(len(fd)))
    etf = _frame(ed, 50 * 1.02 ** np.arange(len(ed)))
    out = splice(etf, fund)
    assert out.attrs["splice_date"] == _ts("2020-01-15")
    assert out.attrs["first_date"] == fd[0]
    assert out.index[0] == fd[1]  # the fund's first row has no return
    assert not out.isna().any().any()
    fund_part = out.loc[:"2020-01-15", "total"]
    etf_part = out.loc["2020-01-16":, "total"]
    np.testing.assert_allclose(fund_part, 0.01)  # includes the ETF's first date
    np.testing.assert_allclose(etf_part, 0.02)
    assert len(out) == len(fd) - 1


def test_splice_columns_price_total_and_dividend_yield():
    d = pd.bdate_range("2021-01-04", periods=6)
    close = np.array([10.0, 10.0, 11.0, 11.0, 11.0, 11.0])
    div = np.array([0, 0, 0, 0.22, 0, 0])
    adj = np.array([9.8, 9.8, 10.78, 11.0, 11.0, 11.0])
    fund = _frame(d, close, adj, div)
    etf = _frame(d[4:], close[4:])
    out = splice(etf, fund)
    assert out.loc[d[2], "price"] == pytest.approx(0.1)
    assert out.loc[d[3], "div_yield"] == pytest.approx(0.22 / 11.0)
    assert out.loc[d[3], "total"] == pytest.approx(11.0 / 10.78 - 1)


def test_overlap_stats_identical_series():
    rng = np.random.default_rng(1)
    d = pd.bdate_range("2010-01-01", periods=800)
    close = 100 * np.cumprod(1 + rng.normal(0.0004, 0.01, len(d)))
    fund = _frame(d, close)
    etf = _frame(d[200:], close[200:] * 0.5)  # different price level, same returns
    st = overlap_stats(etf, fund)
    assert st["monthly_corr"] == pytest.approx(1.0)
    assert st["gap_points"] == pytest.approx(0.0, abs=1e-9)
    assert st["start"] == d[200] and st["n_days"] == len(d) - 201

# ---------------------------------------------------------------------------
# Cash and calendar
# ---------------------------------------------------------------------------

def test_constant_5pct_tbill_compounds_to_5pct_a_year():
    cal = pd.bdate_range("2019-01-01", periods=252)
    cash = cash_returns(pd.Series(5.0, index=cal), cal)
    assert (1 + cash).prod() == pytest.approx(1.05)


def test_cash_uses_previous_day_yield_and_forward_fills():
    cal = pd.bdate_range("2022-03-01", periods=5)
    irx = pd.Series([1.0, 2.0, 4.0, 5.0], index=cal.delete(2))  # third day missing
    cash = cash_returns(irx, cal)
    # levels on the calendar: 1, 2, 2 (ffill), 4, 5; day t uses t-1; day 0 uses its own.
    expected_y = np.array([1.0, 1.0, 2.0, 2.0, 4.0])
    np.testing.assert_allclose(cash.to_numpy(), (1 + expected_y / 100) ** (1 / 252) - 1)


def test_cash_negative_yield_used_as_is():
    cal = pd.bdate_range("2020-03-02", periods=3)
    cash = cash_returns(pd.Series([-0.1, -0.1, -0.1], index=cal), cal)
    assert (cash < 0).all()


def test_last_complete_month_end():
    d = pd.bdate_range("2020-01-01", "2020-03-10")
    assert last_complete_month_end(d) == _ts("2020-02-28")

# ---------------------------------------------------------------------------
# Mix simulator
# ---------------------------------------------------------------------------

def _rets(seed: int, start: str = "2018-06-01", end: str = "2021-06-30", cols=("a", "b")) -> pd.DataFrame:
    d = pd.bdate_range(start, end)
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0.0004, 0.01, (len(d), len(cols))), index=d, columns=list(cols))


def test_mix_of_identical_assets_equals_the_asset():
    r = _rets(2)
    r["b"] = r["a"]
    mix = simulate_mix(r, {"a": 0.5, "b": 0.5}, cost_bps=2.0)
    single = simulate_mix(r, {"a": 1.0}, cost_bps=2.0)
    np.testing.assert_allclose(mix.to_numpy(), single.to_numpy())


def test_full_weight_zero_cost_reproduces_asset():
    r = _rets(3)
    eq = simulate_mix(r, {"a": 1.0, "b": 0.0}, cost_bps=0.0, start="2018-05-31")
    assert eq.index[0] == _ts("2018-05-31") and eq.iloc[0] == 1.0
    np.testing.assert_allclose(eq.iloc[1:].to_numpy(), (1 + r["a"]).cumprod().to_numpy())


def test_weights_drift_then_reset_on_last_december_day_with_cost():
    d = pd.bdate_range("2020-12-21", "2021-01-08").delete([8, 9])  # drop 12-31 and 01-01: last December day is 12-30
    assert d[7] == _ts("2020-12-30") and d[8] == _ts("2021-01-04")
    r = pd.DataFrame({"a": 0.01, "b": 0.0}, index=d)
    eq0, w0 = simulate_mix_path(r, {"a": 0.6, "b": 0.4}, cost_bps=0.0)
    eqc, wc = simulate_mix_path(r, {"a": 0.6, "b": 0.4}, cost_bps=2.0)
    assert w0.loc["2020-12-29", "a"] > 0.6  # drifted
    np.testing.assert_allclose(w0.loc["2020-12-30"].to_numpy(), [0.6, 0.4])  # reset at that close
    assert w0.loc["2021-01-04", "a"] > 0.6  # drifting again
    # Cost: turnover is the sum of |weight change| as a fraction of equity.
    a_val, b_val = 0.6 * 1.01 ** 8, 0.4
    drifted_a = a_val / (a_val + b_val)
    turnover = 2 * (drifted_a - 0.6)
    assert eqc.loc["2020-12-30"] == pytest.approx(eq0.loc["2020-12-30"] * (1 - 2e-4 * turnover))
    assert eqc.loc["2020-12-29"] == pytest.approx(eq0.loc["2020-12-29"])  # initial purchase free


def test_mix_rejects_bad_weights():
    with pytest.raises(ValueError):
        simulate_mix(_rets(4), {"a": 0.7, "b": 0.2})

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def test_metrics_drawdown_and_underwater_on_hand_built_curve():
    dates = pd.DatetimeIndex(["2020-01-01", "2020-01-10", "2020-02-10", "2020-03-20", "2020-04-01", "2020-05-01"])
    eq = pd.Series([1.0, 1.2, 0.9, 1.2, 1.3, 1.1], index=dates)
    m = metrics(eq, pd.Series(0.0, index=dates))
    assert m["max_drawdown"] == pytest.approx(-0.25)  # 0.9 / 1.2 - 1
    # 2020-01-10 high regained on 2020-03-20: 21 + 29 + 20 = 70 days; 2020-04-01 high never regained: 30 days.
    assert m["longest_underwater_days"] == 70
    assert longest_underwater_days(eq.iloc[:3]) == 31  # never regained: to the end (01-10 -> 02-10)
    assert m["cagr"] == pytest.approx(1.1 ** (365.25 / 121) - 1)


def test_calendar_years_full_only_and_worst_12m():
    d = pd.bdate_range("2019-06-03", "2021-11-30")
    eq = pd.Series(np.linspace(1.0, 2.0, len(d)), index=d)
    years = calendar_year_returns(eq)
    assert list(years.index) == [2020]  # 2019 starts mid-year, 2021 ends in November
    assert years[2020] == pytest.approx(eq.loc["2020"].iloc[-1] / eq.loc["2019"].iloc[-1] - 1)
    m = metrics(eq, pd.Series(0.0, index=d))
    assert m["worst_year"] == 2020
    lv = eq.groupby(eq.index.to_period("M")).last()
    assert m["worst_12m"] == pytest.approx((lv / lv.shift(12) - 1).min())


def test_sharpe_from_monthly_excess_returns():
    d = pd.bdate_range("2015-01-01", "2019-12-31")
    rng = np.random.default_rng(5)
    eq = pd.Series(np.cumprod(1 + rng.normal(0.0004, 0.01, len(d))), index=d)
    cash = pd.Series(0.0001, index=d)
    m = metrics(eq, cash)
    monthly = to_monthly(eq)
    cash_lv = (1 + cash.where(cash.index != d[0], 0.0)).cumprod()
    ex = monthly - to_monthly(cash_lv)
    assert m["sharpe"] == pytest.approx(ex.mean() / ex.std(ddof=0) * np.sqrt(12))
    assert m["vol"] == pytest.approx(monthly.std(ddof=0) * np.sqrt(12))


def test_episode_drawdown_takes_peak_inside_window():
    d = pd.DatetimeIndex(["2020-01-02", "2020-02-03", "2020-02-10", "2020-02-20", "2020-03-02"])
    eq = pd.Series([2.0, 1.5, 1.8, 1.2, 1.3], index=d)
    assert episode_drawdown(eq, "2020-02-01", "2020-03-31") == pytest.approx(1.2 / 1.8 - 1)  # not 1.2 / 2.0

# ---------------------------------------------------------------------------
# Rolling windows
# ---------------------------------------------------------------------------

def test_rolling_window_count_and_alignment():
    idx = pd.date_range("2000-01-31", periods=150, freq="ME")
    rng = np.random.default_rng(6)
    b = pd.Series(rng.normal(0.005, 0.04, 150), index=idx)
    a = b + 0.002  # same volatility, higher mean: wins every window
    cash = pd.Series(0.001, index=idx)
    w = rolling_window_sharpes(a, b, cash, years=10)
    assert len(w) == 150 - 119
    assert w["start"].iloc[0] == idx[0] and w["end"].iloc[0] == idx[119]
    assert w["start"].iloc[-1] == idx[30] and w["end"].iloc[-1] == idx[149]
    assert w["a_wins"].all()
    ex = (a - cash).iloc[30:150]
    assert w["sharpe_a"].iloc[-1] == pytest.approx(ex.mean() / ex.std(ddof=0) * np.sqrt(12))


def test_rolling_window_rejects_mismatched_index():
    idx = pd.date_range("2000-01-31", periods=130, freq="ME")
    s = pd.Series(0.01, index=idx)
    with pytest.raises(ValueError):
        rolling_window_sharpes(s, s.iloc[1:], s)

# ---------------------------------------------------------------------------
# Trend rule
# ---------------------------------------------------------------------------

def test_trend_month_end_timing():
    d = pd.bdate_range("2021-01-04", "2021-03-31")
    rising = d <= "2021-02-19"
    steps = np.where(rising, 1.0, -2.0)
    idx = pd.Series(100 + np.cumsum(steps), index=d)
    pos = trend_positions(idx, window=3, check="month_end")
    # First check: 2021-01-29 (signal True), filled at the close of 2021-02-01.
    assert pos.loc[:"2021-01-29"].isna().all()
    assert pos.first_valid_index() == _ts("2021-02-01")
    # Held through February even though the price turned on 02-22; the 02-26 check says out,
    # effective from the close of 03-01.
    assert pos.loc["2021-02-01":"2021-02-26"].all()
    assert not pos.loc["2021-03-01":].any()


def test_trend_daily_timing_is_one_day_delay():
    d = pd.bdate_range("2021-01-04", periods=40)
    rng = np.random.default_rng(7)
    idx = pd.Series(np.cumprod(1 + rng.normal(0, 0.02, 40)), index=d)
    pos = trend_positions(idx, window=5, check="daily")
    sma = idx.rolling(5).mean()
    for t in range(5, 40):
        assert bool(pos.iloc[t]) == bool(idx.iloc[t - 1] > sma.iloc[t - 1])
    assert pos.iloc[:5].isna().all()


@pytest.mark.parametrize("check", ["month_end", "daily"])
def test_trend_no_look_ahead(check):
    d = pd.bdate_range("2015-01-01", periods=600)
    rng = np.random.default_rng(8)
    idx = pd.Series(100 * np.cumprod(1 + rng.normal(0.0003, 0.015, 600)), index=d)
    base = trend_positions(idx, window=50, check=check)
    for t in range(60, 598, 37):
        changed = idx.copy()
        changed.iloc[t + 1:] *= rng.uniform(0.3, 3.0, len(idx) - t - 1)
        new = trend_positions(changed, window=50, check=check)
        pd.testing.assert_series_equal(new.iloc[:t + 2], base.iloc[:t + 2])

# ---------------------------------------------------------------------------
# Taxable simulator
# ---------------------------------------------------------------------------

def _zeros(idx: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(0.0, index=idx)


def test_taxable_all_in_no_dividends_no_tax_reproduces_price():
    d = pd.bdate_range("2020-01-01", periods=300)
    pr = pd.Series(np.random.default_rng(9).normal(0.0005, 0.01, 300), index=d)
    res = simulate_taxable(pr, _zeros(d), _zeros(d), pd.Series(True, index=d), 0.0, 0.0)
    expected = (1 + pr.where(pr.index != d[0], 0.0)).cumprod()  # row 0 is the start close
    np.testing.assert_allclose(res.equity.to_numpy(), expected.to_numpy())
    assert res.n_switches == 0 and res.tax_paid == 0.0
    assert res.final_after_liquidation == pytest.approx(expected.iloc[-1])


def test_taxable_final_sale_long_and_short_hold():
    d = pd.DatetimeIndex(["2020-01-01", "2021-06-01"])  # 517 days: long-term
    pr = pd.Series([0.0, 0.5], index=d)
    res = simulate_taxable(pr, _zeros(d), _zeros(d), pd.Series(True, index=d), 0.24, 0.15)
    assert res.equity.iloc[-1] == pytest.approx(1.5)  # before the final sale
    assert res.final_after_liquidation == pytest.approx(1 + 0.5 * (1 - 0.15))
    assert res.long_term_gains == pytest.approx(0.5) and res.final_tax == pytest.approx(0.075)
    d2 = pd.DatetimeIndex(["2020-01-01", "2020-12-31"])  # 365 days: not MORE than 365 -> short-term
    res2 = simulate_taxable(pr.set_axis(d2), _zeros(d2), _zeros(d2), pd.Series(True, index=d2), 0.24, 0.15)
    assert res2.final_after_liquidation == pytest.approx(1 + 0.5 * (1 - 0.24))


def test_taxable_hand_worked_trades():
    # cost 0, no dividends, no interest. ord 24%, lt 15%.
    d = pd.DatetimeIndex(["2020-01-01", "2020-03-01", "2020-04-01", "2020-06-01",
                          "2020-07-01", "2021-08-01", "2021-09-01", "2021-10-01"])
    pr = pd.Series([0.0, 0.20, 0.30, -0.25, 0.40, 0.50, 0.70, 0.10], index=d)  # 0.30/0.40/0.70 fall on cash days
    pos = pd.Series([True, False, True, False, True, False, True, True], index=d)
    res = simulate_taxable(pr, _zeros(d), _zeros(d), pos, 0.24, 0.15, cost_bps=0.0)
    # d0 2020-01-01  start in stocks: value 1, basis 1, entry 2020-01-01.
    # d1 2020-03-01  +20% -> 1.2. Exit: gain 0.2, held 60 days -> short-term, tax 0.24*0.2 = 0.048. Cash 1.152.
    # d2 2020-04-01  in cash (the +30% is not earned). Entry: value 1.152 = basis, entry 2020-04-01.
    # d3 2020-06-01  -25% -> 0.864. Exit: loss 0.288 -> carry-forward pool 0.288. Cash 0.864.
    # d4 2020-07-01  Entry: value 0.864 = basis, entry 2020-07-01.
    # d5 2021-08-01  +50% -> 1.296. Exit: gain 0.432 - pool 0.288 = 0.144 taxable, held 396 days -> long-term,
    #                tax 0.15*0.144 = 0.0216. Cash 1.296 - 0.0216 = 1.2744. Pool 0.
    # d6 2021-09-01  Entry: value 1.2744 = basis, entry 2021-09-01.
    # d7 2021-10-01  +10% -> 1.40184. Final sale: gain 0.12744, held 30 days -> short-term,
    #                tax 0.24*0.12744 = 0.0305856. After liquidation 1.3712544.
    np.testing.assert_allclose(res.equity.to_numpy(),
                               [1.0, 1.152, 1.152, 0.864, 0.864, 1.2744, 1.2744, 1.40184])
    assert res.n_switches == 6
    assert res.tax_paid == pytest.approx(0.048 + 0.0216)
    assert res.final_tax == pytest.approx(0.0305856)
    assert res.final_after_liquidation == pytest.approx(1.3712544)
    assert res.short_term_gains == pytest.approx(0.2 + 0.12744)
    assert res.long_term_gains == pytest.approx(0.144)
    assert res.loss_carryforward == pytest.approx(0.0)


def test_taxable_dividend_tax_reinvests_into_basis():
    d = pd.DatetimeIndex(["2020-01-01", "2020-01-02"])
    dy = pd.Series([0.0, 0.02], index=d)
    res = simulate_taxable(_zeros(d), dy, _zeros(d), pd.Series(True, index=d), 0.24, 0.15)
    # dividend 0.02 on value 1.0; tax 0.003; 0.017 reinvested -> value and basis 1.017; final gain 0.
    assert res.equity.iloc[-1] == pytest.approx(1.017)
    assert res.tax_paid == pytest.approx(0.003)
    assert res.final_after_liquidation == pytest.approx(1.017)


def test_taxable_cash_interest_taxed_at_ordinary_rate():
    d = pd.bdate_range("2020-01-01", periods=3)
    cr = pd.Series(0.01, index=d)
    res = simulate_taxable(_zeros(d), _zeros(d), cr, pd.Series(False, index=d), 0.24, 0.15)
    assert res.equity.iloc[-1] == pytest.approx(1.0076 ** 2)
    assert res.final_after_liquidation == pytest.approx(1.0076 ** 2)


def test_taxable_switch_cost_and_loss_pool():
    d = pd.bdate_range("2020-01-01", periods=3)
    pos = pd.Series([True, False, True], index=d)
    res = simulate_taxable(_zeros(d), _zeros(d), _zeros(d), pos, 0.24, 0.15, cost_bps=2.0)
    # Exit: proceeds 0.9998, loss 0.0002 to the pool. Entry: 0.9998 * 0.9998, basis equal.
    assert res.equity.iloc[1] == pytest.approx(0.9998)
    assert res.equity.iloc[2] == pytest.approx(0.9998 ** 2)
    assert res.n_switches == 2
    assert res.loss_carryforward == pytest.approx(0.0002)
    assert res.tax_paid == 0.0


def test_taxable_rejects_undefined_position():
    d = pd.bdate_range("2020-01-01", periods=3)
    pos = pd.Series([pd.NA, True, True], index=d, dtype="boolean")
    with pytest.raises(ValueError):
        simulate_taxable(_zeros(d), _zeros(d), _zeros(d), pos, 0.24, 0.15)
