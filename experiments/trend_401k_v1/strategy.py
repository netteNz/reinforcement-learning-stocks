"""Paired sell/buy rules, the yearly learner and the contribution account. Pure functions, no file access."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import numpy as np
import pandas as pd

from src.portfolio_policy import _inflow_alloc, solve_monthly_irr

SELL_RULES = ("avg100", "avg200", "drop10", "drop20")
BUY_RULES = ("above50", "above200", "halfway", "cheaper10")
FIXED_PAIR = "avg200/above200"
HOLD = "hold"
PAIRS = (HOLD, *(f"{s}/{b}" for s in SELL_RULES for b in BUY_RULES))
HIGH_WINDOW = 252
COST = 2.0 / 10_000.0
FIRST_LEARNED_YEAR = 1947
K_YEARS = 10


def month_ends(dates: pd.DatetimeIndex) -> np.ndarray:
    """Row numbers of each month's last session. The final row never counts: its month may not be over."""
    p = dates.to_period("M")
    return np.flatnonzero(p[:-1] != p[1:])


def pair_position(level: pd.Series, pair: str) -> pd.Series:
    """1.0 = in stocks from this close on (earns the next day), 0.0 = in T-bills, NaN = not started.

    A decision at month-end row c uses closes up to c and fills at the close of c + 1.
    """
    x = level.to_numpy(dtype=np.float64)
    high = level.rolling(HIGH_WINDOW, min_periods=HIGH_WINDOW).max().to_numpy()
    avg = {n: level.rolling(n, min_periods=n).mean().to_numpy() for n in (50, 100, 200)}
    checks = [c for c in month_ends(pd.DatetimeIndex(level.index)) if np.isfinite(high[c])]
    pos = np.full(len(x), np.nan)
    if not checks:
        return pd.Series(pos, index=level.index)
    if pair == HOLD:
        pos[checks[0] + 1 :] = 1.0
        return pd.Series(pos, index=level.index)

    sell, buy = pair.split("/")
    sell_on = {
        "avg100": x <= avg[100], "avg200": x <= avg[200], "drop10": x <= 0.9 * high, "drop20": x <= 0.8 * high,
    }[sell]
    invested, armed = True, True
    sale_row, peak = 0, 0.0
    for c in checks:
        if invested:
            if not sell_on[c]:
                armed = True
            elif armed:
                invested, sale_row, peak = False, c + 1, high[c]
        else:
            low = x[sale_row : c + 1].min()
            if {
                "above50": x[c] > avg[50][c],
                "above200": x[c] > avg[200][c],
                "halfway": x[c] >= low + 0.5 * (peak - low),
                "cheaper10": x[c] <= 0.9 * x[sale_row] or x[c] > avg[200][c],
            }[buy]:
                # A dip can be bought while the sell signal is still on, so re-arm only once it is off.
                invested, armed = True, not sell_on[c]
        pos[c + 1 :] = float(invested)
    return pd.Series(pos, index=level.index)


def sleeve_returns(stock: pd.Series, cash: pd.Series, pos: pd.Series) -> pd.Series:
    """Daily return of the stock part. A switch at close t costs COST, charged on day t."""
    held = pos.shift(1)
    switched = (pos != held) & held.notna() & pos.notna()
    out = stock.where(held == 1.0, cash).where(held.notna())
    return (1.0 + out) * (1.0 - COST * switched) - 1.0


def round_trips(stock: pd.Series, cash: pd.Series, pos: pd.Series) -> pd.DataFrame:
    """One row per spell out of stocks: the sell, the buy that closed it, and the extra stock owned."""
    p = pos.dropna()
    s, c, dates = stock.loc[p.index].to_numpy(), cash.loc[p.index].to_numpy(), p.index
    out = p.to_numpy() == 0.0
    starts = np.flatnonzero(out & ~np.r_[False, out[:-1]])
    rows = []
    for a in starts:
        later = np.flatnonzero(~out[a:])
        b = a + later[0] if len(later) else len(out) - 1
        path = np.cumprod(1.0 + s[a + 1 : b + 1])
        growth = path[-1] if len(path) else 1.0
        edge = float(np.prod(1.0 + c[a + 1 : b + 1]) * (1.0 - COST) ** 2 / growth - 1.0)
        rows.append({
            "sold": dates[a], "bought": dates[b], "closed": bool(len(later)), "days_out": (dates[b] - dates[a]).days,
            "stock_return": float(growth - 1.0), "worst_while_out": float(min(1.0, path.min() if len(path) else 1.0) - 1.0),
            "edge": edge, "win": edge > 0.0,
        })
    cols = ["sold", "bought", "closed", "days_out", "stock_return", "worst_while_out", "edge", "win"]
    return pd.DataFrame(rows, columns=cols)


def counter(trips: pd.DataFrame, years: float) -> dict[str, float]:
    """The win counter, with the sizes that a win rate alone hides."""
    done = trips.loc[trips["closed"]]
    win, loss = done.loc[done["win"], "edge"], done.loc[~done["win"], "edge"]
    return {
        "trades": len(done), "wins": len(win), "win_rate": len(win) / len(done) if len(done) else np.nan,
        "avg_win": win.mean() if len(win) else np.nan, "avg_loss": loss.mean() if len(loss) else np.nan,
        "edge_per_year": float(np.expm1(np.log1p(done["edge"]).sum() / years)),
    }


def sharpe(ret: pd.Series, cash: pd.Series) -> float:
    ex = (ret - cash.reindex(ret.index)).dropna()
    sd = float(ex.std(ddof=1))
    return float(ex.mean() / sd * np.sqrt(252.0)) if sd > 0 else -np.inf


def learn_choices(sleeves: Mapping[str, pd.Series], cash: pd.Series, first_year: int, last_year: int) -> dict[int, str]:
    """For each year, the pair with the best Sharpe on data up to the previous 31 December."""
    out = {}
    for year in range(first_year, last_year + 1):
        end = f"{year - 1}-12-31"
        scores = {name: sharpe(r.loc[:end], cash.loc[:end]) for name, r in sleeves.items()}
        out[year] = max(scores, key=scores.__getitem__)
    return out


def stitch(positions: Mapping[str, pd.Series], choices: Mapping[int, str]) -> pd.Series:
    """Follow each year's chosen pair from that year's first close."""
    index = next(iter(positions.values())).index
    out = pd.Series(np.nan, index=index)
    for year, name in choices.items():
        mask = index.year == year
        out[mask] = positions[name][mask]
    return out


def risk_ratio(sleeve: pd.Series, stock: pd.Series, year: int) -> float:
    """k for `year`: volatility of the rule's stock part over that of stocks, previous K_YEARS years."""
    window = slice(f"{year - K_YEARS}-01-01", f"{year - 1}-12-31")
    r = sleeve.loc[window].dropna()
    if len(r) < 0.95 * K_YEARS * 240:
        raise ValueError(f"{year}: only {len(r)} days of history, {K_YEARS} years needed")
    return float(min(1.0, r.std(ddof=1) / stock.loc[r.index].std(ddof=1)))


class Account(NamedTuple):
    irr: float
    max_drawdown: float  # of the unit value, so contributions cannot hide a fall
    account_drawdown: float
    vol: float
    final_multiple: float
    unit: pd.Series


def _drawdown(x: np.ndarray) -> float:
    return float((x / np.maximum.accumulate(x) - 1.0).min())


def run_account(
    stock_part: pd.Series, bonds: pd.Series, stock_weight: float | Mapping[int, float],
    cpi: pd.Series, start: str | pd.Timestamp, end: str | pd.Timestamp,
) -> Account:
    """Monthly contributions from $0. `start` and `end` are session dates; the first deposit is at the `start` close.

    `stock_weight` may be given per year; a new year's weight applies from the previous December rebalance.
    """
    r = pd.concat([stock_part, bonds], axis=1).loc[start:end]
    if len(r) < 2 or r.iloc[1:].isna().any().any():
        raise ValueError(f"missing returns between {start} and {end}")
    dates, x = pd.DatetimeIndex(r.index), r.to_numpy(dtype=np.float64)
    marks = [0, *(i for i in month_ends(dates) if i > 0), len(dates) - 1]
    price = cpi.to_numpy(dtype=np.float64)[np.searchsorted(cpi.index.to_period("M"), dates[marks].to_period("M"))]

    def target(row: int) -> np.ndarray:
        year = dates[row].year + (dates[row].month == 12)
        w = stock_weight if isinstance(stock_weight, float) else stock_weight[min(year, max(stock_weight))]
        return np.array([w, 1.0 - w])

    values, flows = np.zeros(2), np.zeros(len(marks))
    unit, account = np.ones(len(dates)), np.zeros(len(dates))
    for j, (a, b) in enumerate(zip(marks[:-1], marks[1:])):
        deposit, w = 100.0 * price[j] / price[0], target(a)
        before = values.sum()
        trade = _inflow_alloc(values, w, deposit)
        if dates[a].month == 12:
            trade = w * (before + deposit) - values
        cost = COST * np.abs(trade).sum()
        values = (values + trade) * (1.0 - cost / (before + deposit))
        flows[j] = -deposit
        if a == 0:
            account[0] = deposit
        path = values * np.cumprod(1.0 + x[a + 1 : b + 1], axis=0)
        # Trading costs reduce the unit value; deposits do not raise it.
        unit[a + 1 : b + 1] = unit[a] * path.sum(axis=1) / (before + deposit)
        account[a + 1 : b + 1] = path.sum(axis=1)
        values = path[-1]
    flows[-1] = values.sum()
    unit_s = pd.Series(unit, index=dates)
    return Account(
        irr=solve_monthly_irr(flows), max_drawdown=_drawdown(unit), account_drawdown=_drawdown(account),
        vol=float(np.std(unit[1:] / unit[:-1] - 1.0, ddof=1) * np.sqrt(252.0)),
        final_multiple=float(flows[-1] / -flows[:-1].sum()), unit=unit_s,
    )


def beats_plain(rule: Account, plain: Account) -> dict[str, bool]:
    return {"return_ok": rule.irr >= plain.irr + 0.003, "drop_ok": -rule.max_drawdown <= -plain.max_drawdown + 0.05}


def beats_holding(rule: Account, held: Account, stock_weight: float) -> dict[str, bool]:
    return {
        "return_ok": rule.irr >= held.irr - 0.01 * stock_weight,
        "drop_ok": -rule.max_drawdown <= 0.75 * -held.max_drawdown,
    }


def bootstrap_gap(a: pd.Series, b: pd.Series, n: int = 2000, block: int = 12, seed: int = 0) -> tuple[float, float, float]:
    """Yearly log-growth gap between two unit values, with a 95% circular block bootstrap interval."""
    monthly = [np.log(u.groupby(u.index.to_period("M")).last()).diff().dropna().to_numpy() for u in (a, b)]
    d = monthly[0] - monthly[1]
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(d), size=(n, -(-len(d) // block)))
    rows = ((starts[:, :, None] + np.arange(block)) % len(d)).reshape(n, -1)[:, : len(d)]
    lo, hi = np.quantile(d[rows].mean(axis=1) * 12.0, [0.025, 0.975])
    return float(d.mean() * 12.0), float(lo), float(hi)
