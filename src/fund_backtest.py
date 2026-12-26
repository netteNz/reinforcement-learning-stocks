"""Fund backtests: spliced fund histories, T-bill cash, a yearly-rebalanced mix simulator,
metrics from monthly returns, rolling-window Sharpe comparison, a month-end 200-day trend
rule and a day-by-day taxable simulator. Pure pandas/numpy; no network, no RL environment.

Timing conventions:
  * A daily return at row t is close t-1 -> close t.
  * Equity curves start at 1.0 on the close before the first return they earn.
  * trend_positions()[t] is the holding at the close of t going forward (earns return t+1).

Usage:
    from src.fund_backtest import load_fund, splice, simulate_mix, metrics
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple, Union

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FUNDS_DIR = ROOT / "data" / "funds"

TRADING_DAYS = 252
MONTHS_PER_YEAR = 12
DAYS_PER_YEAR = 365.25
LONG_TERM_DAYS = 365  # held MORE than this many calendar days -> long-term rate
REQUIRED_COLUMNS = ("Date", "Close", "Adj Close", "Dividends")

DateLike = Union[str, pd.Timestamp]

# ---------------------------------------------------------------------------
# Loading and splicing
# ---------------------------------------------------------------------------

def fund_path(sym: str, funds_dir: Path = FUNDS_DIR) -> Path:
    return Path(funds_dir) / f"{sym.replace('^', '_')}.parquet"


def load_fund(sym: str, funds_dir: Path = FUNDS_DIR) -> pd.DataFrame:
    """Close / Adj Close / Dividends indexed by a normalized, sorted, unique Date."""
    path = fund_path(sym, funds_dir)
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_parquet(path)
    if "Date" not in df.columns and df.index.name == "Date":
        df = df.reset_index()
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")
    df = df[list(REQUIRED_COLUMNS)].copy()
    df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()
    return df.sort_values("Date").drop_duplicates("Date").set_index("Date")


def _dated(df: pd.DataFrame) -> pd.DataFrame:
    """Accept a frame with a Date column or a DatetimeIndex; return it Date-indexed and sorted."""
    if "Date" in df.columns:
        df = df.set_index("Date")
    out = df.copy()
    out.index = pd.DatetimeIndex(out.index).normalize()
    out.index.name = "Date"
    return out.sort_index()


def _returns(df: pd.DataFrame) -> pd.DataFrame:
    prev_close = df["Close"].shift(1)
    return pd.DataFrame({
        "total": df["Adj Close"] / df["Adj Close"].shift(1) - 1.0,
        "price": df["Close"] / prev_close - 1.0,
        "div_yield": df["Dividends"] / prev_close,
    }, index=df.index)


def splice_date(etf: pd.DataFrame) -> pd.Timestamp:
    """The ETF's first date: the last day taken from the older fund."""
    return _dated(etf).index[0]


def splice(etf: pd.DataFrame, fund: pd.DataFrame) -> pd.DataFrame:
    """Daily `total`, `price`, `div_yield` from the fund up to and including the ETF's first
    date (the ETF has no previous close that day), from the ETF after it.

    The fund's first row (no return) is dropped. The splice date is in `.attrs["splice_date"]`
    and the fund's first date (the level the first return starts from) in `.attrs["first_date"]`.
    """
    e, f = _dated(etf), _dated(fund)
    sd = e.index[0]
    if f.index[0] >= sd:
        raise ValueError("older fund must start before the ETF")
    if f.index[-1] < sd:
        raise ValueError("older fund ends before the ETF starts: the splice would leave a gap")
    fr, er = _returns(f), _returns(e)
    out = pd.concat([fr.loc[fr.index <= sd].iloc[1:], er.loc[er.index > sd]])
    out.attrs["splice_date"] = sd
    out.attrs["first_date"] = f.index[0]
    return out


def overlap_stats(etf: pd.DataFrame, fund: pd.DataFrame, end: Optional[DateLike] = None) -> Dict[str, object]:
    """Monthly total-return correlation and each side's compound yearly return on the dates
    both have a return (optionally up to `end`). `gap_points` is |difference| in percentage points."""
    e = _returns(_dated(etf))["total"]
    f = _returns(_dated(fund))["total"]
    both = pd.concat({"etf": e, "fund": f}, axis=1).dropna()
    if end is not None:
        both = both.loc[:pd.Timestamp(end)]
    if both.empty:
        raise ValueError("no overlapping returns")
    start = max(_dated(etf).index[0], _dated(fund).index[0])  # level date before the first common return
    monthly = (1.0 + both).groupby(both.index.to_period("M")).prod() - 1.0
    years = (both.index[-1] - start).days / DAYS_PER_YEAR
    growth = (1.0 + both).prod()
    cagr_etf = float(growth["etf"] ** (1.0 / years) - 1.0)
    cagr_fund = float(growth["fund"] ** (1.0 / years) - 1.0)
    return {
        "start": start, "end": both.index[-1], "n_days": len(both),
        "monthly_corr": float(monthly["etf"].corr(monthly["fund"])),
        "cagr_etf": cagr_etf, "cagr_fund": cagr_fund,
        "gap_points": abs(cagr_etf - cagr_fund) * 100.0,
    }

# ---------------------------------------------------------------------------
# Calendar and cash
# ---------------------------------------------------------------------------

def cash_returns(irx_close: pd.Series, calendar: pd.DatetimeIndex) -> pd.Series:
    """Daily T-bill return on `calendar`: day t earns the yield known at t-1 (annual percent),
    forward-filled over missing days, as (1 + y/100) ** (1/252) - 1. The first day uses its own yield."""
    s = irx_close.sort_index().astype(float)
    cal = pd.DatetimeIndex(calendar)
    # Union first, so a yield published on a non-calendar day still carries forward.
    level = s.reindex(s.index.union(cal)).ffill().reindex(cal)
    y = level.shift(1)
    y.iloc[0] = level.iloc[0]
    if y.isna().any():
        raise ValueError(f"no T-bill yield available on or before {y[y.isna()].index[0].date()}")
    out = (1.0 + y / 100.0) ** (1.0 / TRADING_DAYS) - 1.0
    out.name = "cash"
    return out


def last_complete_month_end(dates: pd.DatetimeIndex) -> pd.Timestamp:
    """Last trading day of the month before the month of the final row."""
    d = pd.DatetimeIndex(dates).sort_values()
    first_of_last_month = d[-1].to_period("M").to_timestamp()
    before = d[d < first_of_last_month]
    if len(before) == 0:
        raise ValueError("no complete month in the data")
    return before[-1]


def december_year_ends(index: pd.DatetimeIndex) -> np.ndarray:
    """True on the last trading day of each December as found in the data.

    The final row is never marked: there is no next row to show the year has ended, and a
    rebalance on the last day would only deduct cost.
    """
    idx = pd.DatetimeIndex(index)
    mask = np.zeros(len(idx), dtype=bool)
    if len(idx) > 1:
        mask[:-1] = (idx.month[:-1] == 12) & (idx.year[1:] != idx.year[:-1])
    return mask

# ---------------------------------------------------------------------------
# Mix simulator
# ---------------------------------------------------------------------------

def simulate_mix_path(
    returns: pd.DataFrame, weights: Mapping[str, float], cost_bps: float = 2.0, start: Optional[DateLike] = None,
) -> Tuple[pd.Series, pd.DataFrame]:
    """Equity and end-of-day weights (after any rebalance). See simulate_mix."""
    names = list(weights)
    missing = [k for k in names if k not in returns.columns]
    if missing:
        raise ValueError(f"no returns for {missing}")
    w = np.array([float(weights[k]) for k in names])
    if abs(w.sum() - 1.0) > 1e-9 or (w < 0).any():
        raise ValueError(f"weights must be non-negative and sum to 1, got {dict(weights)}")
    r = returns[names].to_numpy(dtype=np.float64)
    if not np.isfinite(r).all():
        raise ValueError("returns contain NaN or inf")
    idx = pd.DatetimeIndex(returns.index)
    rebal = december_year_ends(idx)
    cost = cost_bps / 1e4
    n = len(idx)
    eq = np.empty(n + 1)
    eq[0] = 1.0
    held = np.empty((n + 1, len(w)))
    held[0] = w
    values = w.copy()  # initial purchase is free
    for t in range(n):
        values = values * (1.0 + r[t])
        total = values.sum()
        if rebal[t]:
            turnover = np.abs(w * total - values).sum() / total  # fraction of equity traded
            total *= 1.0 - cost * turnover
            values = w * total
        eq[t + 1] = total
        held[t + 1] = values / total
    start_ts = pd.Timestamp(start) if start is not None else idx[0] - pd.offsets.BDay(1)
    full_idx = pd.DatetimeIndex([start_ts]).append(idx)
    return pd.Series(eq, index=full_idx, name="equity"), pd.DataFrame(held, index=full_idx, columns=names)


def simulate_mix(
    returns: pd.DataFrame, weights: Mapping[str, float], cost_bps: float = 2.0, start: Optional[DateLike] = None,
) -> pd.Series:
    """Equity curve (1.0 on `start`, the close before the first return; default one business
    day before) for a portfolio whose weights drift daily and are reset to target at the close
    of the last trading day of each December. Cost = cost_bps/1e4 x turnover (sum of |weight
    change| as a fraction of equity), deducted at the rebalance. Initial purchase is free."""
    return simulate_mix_path(returns, weights, cost_bps, start)[0]

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _month_end_levels(equity: pd.Series) -> pd.Series:
    lv = equity.groupby(equity.index.to_period("M")).last()
    lv.index = lv.index.to_timestamp(how="end").normalize()  # calendar month end, so series align
    return lv


def to_monthly(equity: pd.Series) -> pd.Series:
    """Month-end to month-end returns; a partial first month is dropped. Indexed by calendar month end."""
    lv = _month_end_levels(equity)
    return (lv / lv.shift(1) - 1.0).iloc[1:]


def _cash_level(cash_daily: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    c = cash_daily.reindex(index).astype(float)
    c.iloc[0] = 0.0  # the start close earns nothing
    if c.isna().any():
        raise ValueError("cash returns missing on some equity dates")
    return (1.0 + c).cumprod()


def monthly_cash(cash_daily: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Monthly-compounded T-bill return on the same months as to_monthly(equity on `index`)."""
    return to_monthly(_cash_level(cash_daily, pd.DatetimeIndex(index)))


def sharpe_monthly(monthly: pd.Series, monthly_cash_ret: pd.Series) -> float:
    """Annualized Sharpe of monthly returns over T-bills (ddof=0)."""
    return _sharpe_excess((monthly - monthly_cash_ret).to_numpy(dtype=np.float64))


def _sharpe_excess(ex: np.ndarray) -> float:
    sd = ex.std()
    return float(ex.mean() / sd * np.sqrt(MONTHS_PER_YEAR)) if len(ex) > 1 and sd > 1e-12 else 0.0


def cagr(final: float, start: DateLike, end: DateLike, initial: float = 1.0) -> float:
    days = (pd.Timestamp(end) - pd.Timestamp(start)).days
    return float((final / initial) ** (DAYS_PER_YEAR / days) - 1.0) if days > 0 else float("nan")


def max_drawdown(equity: pd.Series) -> float:
    return float((equity / equity.cummax() - 1.0).min())


def longest_underwater_days(equity: pd.Series) -> int:
    """Calendar days from a high to the day it is regained (to the end if never regained)."""
    v = equity.to_numpy(dtype=np.float64)
    d = pd.DatetimeIndex(equity.index)
    peak, peak_date, under, longest = v[0], d[0], False, 0
    for i in range(1, len(v)):
        if v[i] >= peak * (1.0 - 1e-12):
            if under:
                longest = max(longest, (d[i] - peak_date).days)
                under = False
            peak, peak_date = max(peak, v[i]), d[i]
        else:
            under = True
    if under:
        longest = max(longest, (d[-1] - peak_date).days)
    return int(longest)


def calendar_year_returns(equity: pd.Series) -> pd.Series:
    """Returns for full calendar years only: the base is the prior year's last close, and the
    year's last observation must fall in December (callers truncate to a complete month end)."""
    years = equity.index.year
    last = equity.groupby(years).last()
    last_date = equity.index.to_series().groupby(years).last()
    out = {}
    for prev, y in zip(last.index[:-1], last.index[1:]):
        if y == prev + 1 and last_date[y].month == 12:
            out[int(y)] = float(last[y] / last[prev] - 1.0)
    return pd.Series(out, dtype=float)


def metrics(equity: pd.Series, cash_daily: pd.Series) -> Dict[str, object]:
    monthly = to_monthly(equity)
    cash_m = monthly_cash(cash_daily, equity.index)
    years = calendar_year_returns(equity)
    lv = _month_end_levels(equity)
    roll12 = (lv / lv.shift(12) - 1.0).dropna()
    return {
        "start": equity.index[0], "end": equity.index[-1],
        "cagr": cagr(float(equity.iloc[-1]), equity.index[0], equity.index[-1], float(equity.iloc[0])),
        "vol": float(monthly.std(ddof=0) * np.sqrt(MONTHS_PER_YEAR)),
        "sharpe": sharpe_monthly(monthly, cash_m),
        "max_drawdown": max_drawdown(equity),
        "longest_underwater_days": longest_underwater_days(equity),
        "worst_calendar_year": float(years.min()) if len(years) else float("nan"),
        "worst_year": int(years.idxmin()) if len(years) else None,
        "worst_12m": float(roll12.min()) if len(roll12) else float("nan"),
    }


def episode_drawdown(equity: pd.Series, start: DateLike, end: DateLike) -> float:
    """Max drawdown within [start, end], with the peak also taken inside the window."""
    w = equity.loc[pd.Timestamp(start):pd.Timestamp(end)]
    return max_drawdown(w) if len(w) else float("nan")

# ---------------------------------------------------------------------------
# Rolling windows
# ---------------------------------------------------------------------------

def rolling_window_sharpes(
    monthly_a: pd.Series, monthly_b: pd.Series, monthly_cash_ret: pd.Series, years: int = 10,
) -> pd.DataFrame:
    """One row per window of years*12 consecutive monthly returns, stepping one month.
    `start`/`end` are the month labels of the first and last return in the window."""
    if not (monthly_a.index.equals(monthly_b.index) and monthly_a.index.equals(monthly_cash_ret.index)):
        raise ValueError("monthly series must share one index")
    n = years * MONTHS_PER_YEAR
    a = (monthly_a - monthly_cash_ret).to_numpy(dtype=np.float64)
    b = (monthly_b - monthly_cash_ret).to_numpy(dtype=np.float64)
    rows = []
    for i in range(len(a) - n + 1):
        sa, sb = _sharpe_excess(a[i:i + n]), _sharpe_excess(b[i:i + n])
        rows.append({"start": monthly_a.index[i], "end": monthly_a.index[i + n - 1],
                     "sharpe_a": sa, "sharpe_b": sb, "a_wins": bool(sa > sb)})
    return pd.DataFrame(rows, columns=["start", "end", "sharpe_a", "sharpe_b", "a_wins"])

# ---------------------------------------------------------------------------
# Trend rule
# ---------------------------------------------------------------------------

def trend_positions(index: pd.Series, window: int = 200, check: str = "month_end") -> pd.Series:
    """Nullable-bool position: True = in stocks at the close of t going forward (earns t+1).

    Signal at day m: index[m] > mean(index[m-window+1..m]). The trade fills at the close of the
    next trading day m+1. "month_end" checks only on each month's last trading day and holds in
    between; "daily" checks every day. NA until the first actionable signal has filled.
    """
    if check not in ("month_end", "daily"):
        raise ValueError(f"check must be 'month_end' or 'daily', got {check!r}")
    s = index.astype(float)
    sma = s.rolling(window, min_periods=window).mean()
    signal = pd.Series((s > sma).to_numpy(), index=s.index, dtype="boolean").mask(sma.isna())
    if check == "daily":
        return signal.shift(1)
    p = pd.DatetimeIndex(s.index).to_period("M")
    is_check = np.zeros(len(s), dtype=bool)
    is_check[:-1] = p[:-1] != p[1:]  # last row of a month, judged by the next row's date only
    return signal.where(is_check).shift(1).ffill()

# ---------------------------------------------------------------------------
# Taxable simulator
# ---------------------------------------------------------------------------

@dataclass
class TaxableResult:
    equity: pd.Series                 # after-tax value each close, before any final sale
    final_after_liquidation: float
    n_switches: int                   # entries + exits after the start
    short_term_gains: float           # taxable gains (after loss offset) taxed at the ordinary rate, incl. final sale
    long_term_gains: float            # same, at the long-term rate
    tax_paid: float                   # dividends, interest and exits during the run
    final_tax: float                  # tax on the final sale only
    loss_carryforward: float          # unused losses at the end


def _realize(gain: float, pool: float, held_days: int, ord_rate: float, lt_rate: float) -> Tuple[float, float, float, bool]:
    """(tax, new pool, taxable gain, is_long_term) for one sale."""
    long_term = held_days > LONG_TERM_DAYS
    if gain < 0:
        return 0.0, pool - gain, 0.0, long_term
    used = min(pool, gain)
    taxable = gain - used
    return taxable * (lt_rate if long_term else ord_rate), pool - used, taxable, long_term


def simulate_taxable(
    price_ret: pd.Series, div_yield: pd.Series, cash_ret: pd.Series, position: pd.Series,
    ord_rate: float, lt_rate: float, cost_bps: float = 2.0,
) -> TaxableResult:
    """Day-by-day after-tax simulation of switching between stocks and T-bills.

    Row 0 is the start close (its returns are ignored): value 1.0, basis 1.0, free of cost,
    in whatever position[0] says. Day t earns according to position[t-1]; a change in position
    at t trades at the close of t. Rules: dividends taxed at lt_rate and the rest reinvested
    into the same lot; interest taxed at ord_rate; on exit proceeds = value x (1 - cost), a loss
    joins one carry-forward pool and a gain is reduced by the pool, the rest taxed at lt_rate
    if held > 365 calendar days else ord_rate; on entry value = cash x (1 - cost) = basis.
    """
    idx = pd.DatetimeIndex(position.index)
    for name, s in (("price_ret", price_ret), ("div_yield", div_yield), ("cash_ret", cash_ret)):
        if not pd.DatetimeIndex(s.index).equals(idx):
            raise ValueError(f"{name} index differs from position index")
    if position.isna().any():
        raise ValueError("position has undefined days")
    pos = position.to_numpy(dtype=bool)
    pr = price_ret.to_numpy(dtype=np.float64)
    dy = div_yield.to_numpy(dtype=np.float64)
    cr = cash_ret.to_numpy(dtype=np.float64)
    cost = cost_bps / 1e4
    n = len(idx)
    eq = np.empty(n)
    value = basis = 1.0
    entry = idx[0]
    eq[0] = 1.0
    pool = tax = st = lt = 0.0
    switches = 0
    for t in range(1, n):
        if pos[t - 1]:
            dividend = value * dy[t]  # on the previous close's value
            value = value * (1.0 + pr[t]) + dividend * (1.0 - lt_rate)
            basis += dividend * (1.0 - lt_rate)
            tax += dividend * lt_rate
        else:
            interest = value * cr[t]
            value += interest * (1.0 - ord_rate)
            tax += interest * ord_rate
        if pos[t] != pos[t - 1]:
            switches += 1
            if pos[t - 1]:  # exit
                proceeds = value * (1.0 - cost)
                t_tax, pool, taxable, is_lt = _realize(proceeds - basis, pool, (idx[t] - entry).days, ord_rate, lt_rate)
                lt, st = (lt + taxable, st) if is_lt else (lt, st + taxable)
                tax += t_tax
                value = proceeds - t_tax
            else:  # entry
                value = value * (1.0 - cost)
                basis, entry = value, idx[t]
        eq[t] = value
    final_tax = 0.0
    if pos[-1]:
        # No trading cost on the final sale.
        final_tax, pool, taxable, is_lt = _realize(value - basis, pool, (idx[-1] - entry).days, ord_rate, lt_rate)
        lt, st = (lt + taxable, st) if is_lt else (lt, st + taxable)
    return TaxableResult(
        equity=pd.Series(eq, index=idx, name="equity"),
        final_after_liquidation=float(value - final_tax), n_switches=switches,
        short_term_gains=float(st), long_term_gains=float(lt), tax_paid=float(tax), final_tax=float(final_tax),
        loss_carryforward=float(pool),
    )

# ---------------------------------------------------------------------------
# Buy-back (re-entry) rules for the month-end trend rule (.claude/plans/reentry-rule-test.md)
# ---------------------------------------------------------------------------

RULES = ("plain", "daily200", "ma50", "bounce10", "halfway")
REENTRY_EVENTS = ("", "sell", "buy", "buy_probation", "stop_out", "probation_end")
_IN, _OUT, _PROBATION = "in", "out", "probation"


def _month_end_mask(dates: pd.DatetimeIndex) -> np.ndarray:
    """Check days exactly as trend_positions: the next row is in a different month; the last row never."""
    p = pd.DatetimeIndex(dates).to_period("M")
    mask = np.zeros(len(p), dtype=bool)
    mask[:-1] = p[:-1] != p[1:]
    return mask


def reentry_path(
    index: pd.Series, rule: str, window: int = 200, fast_window: int = 50, bounce: float = 0.10,
    retrace: float = 0.5, lookback: int = 252,
) -> pd.DataFrame:
    """Per-row state machine log for one buy-back rule. All windows count rows.

    Columns (one row per row of `index`):
      * position: nullable bool, the holding at the close of t going forward (earns t+1); same
        convention and NA pattern as trend_positions.
      * state: "in" / "out" / "probation" in effect at the close of t (decided at t-1); NA before the
        first defined day.
      * event: the decision made with information up to the close of t; it takes effect at the close
        of t+1 (sets position[t+1]). One of REENTRY_EVENTS. A decision on the last row affects nothing.
      * low, pre_high: tracked lowest close since the sale and highest close in the `lookback` rows up
        to the sale-decision day, after processing t; NaN while in the normal "in" state.

    Selling (state "in") is the month-end rule: on a check day with NOT index > sma, sell.
    While "out", the low is updated first, then the rule's buy test runs; every non-plain rule also
    buys on the plain condition (check day and index > sma) as a backstop. A buy with index > sma
    goes to "in"; otherwise to "probation" (only ma50 / bounce10 / halfway can do that). In
    probation the month-end sell check is paused: a close below the tracked low sells (stop-out,
    the low restarts there, pre_high kept); a check day with index > sma ends probation.
    """
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
    if min(window, fast_window, lookback) < 1:
        raise ValueError("window, fast_window and lookback must be at least 1 row")
    s = index.astype(float)
    v = s.to_numpy(dtype=np.float64)
    n = len(v)
    sma = s.rolling(window, min_periods=window).mean().to_numpy()
    fast = s.rolling(fast_window, min_periods=fast_window).mean().to_numpy()
    is_check = _month_end_mask(s.index)

    pos = np.full(n, -1, dtype=np.int8)          # -1 = NA
    state = np.full(n, None, dtype=object)
    event = np.full(n, "", dtype=object)
    low_col = np.full(n, np.nan)
    ph_col = np.full(n, np.nan)

    starts = np.flatnonzero(is_check & ~np.isnan(sma))
    if len(starts):
        m = int(starts[0])

        def pre_high_at(t: int) -> float:
            return float(v[max(0, t - lookback + 1):t + 1].max())

        # Start state at the first check day with a defined average; position[m+1] is the first
        # defined value. A start OUT treats m as the sale-decision day.
        cur = _IN if v[m] > sma[m] else _OUT
        low = ph = np.nan
        if cur == _OUT:
            low, ph = float(v[m]), pre_high_at(m)
            low_col[m], ph_col[m] = low, ph
        for t in range(m + 1, n):
            state[t] = cur
            pos[t] = 0 if cur == _OUT else 1
            above = bool(v[t] > sma[t])
            plain_buy = bool(is_check[t]) and above
            nxt, ev = cur, ""
            if cur == _IN:
                if is_check[t] and not above:
                    nxt, ev = _OUT, "sell"
                    low, ph = float(v[t]), pre_high_at(t)
            elif cur == _OUT:
                low = min(low, float(v[t]))
                if rule == "plain":
                    fire = plain_buy
                elif rule == "daily200":
                    fire = above
                elif rule == "ma50":
                    fire = bool(v[t] > fast[t])  # False while fast is undefined (NaN)
                elif rule == "bounce10":
                    fire = bool(v[t] >= low * (1.0 + bounce))
                else:  # halfway
                    fire = bool(ph > low and v[t] >= low + retrace * (ph - low))
                fire = fire or plain_buy  # backstop: never out when the plain rule would buy
                if fire:
                    nxt, ev = (_IN, "buy") if above else (_PROBATION, "buy_probation")
            else:  # probation
                if v[t] < low:
                    nxt, ev = _OUT, "stop_out"
                    low = float(v[t])
                elif plain_buy:
                    nxt, ev = _IN, "probation_end"
            event[t] = ev
            cur = nxt
            if cur == _IN:
                low = ph = np.nan
            low_col[t], ph_col[t] = low, ph

    position = pd.array(np.where(pos < 0, None, pos == 1).tolist(), dtype="boolean")
    return pd.DataFrame({
        "position": position,
        "state": state,  # plain ndarrays: no index alignment against s.index
        "low": low_col, "pre_high": ph_col,
        "event": event,
    }, index=s.index)


def reentry_positions(
    index: pd.Series, rule: str, window: int = 200, fast_window: int = 50, bounce: float = 0.10,
    retrace: float = 0.5, lookback: int = 252,
) -> pd.Series:
    """Nullable-bool position for a buy-back rule (see reentry_path); same convention as
    trend_positions. rule="plain" equals trend_positions(index, window, "month_end")."""
    path = reentry_path(index, rule, window, fast_window, bounce, retrace, lookback)
    out = path["position"].copy()
    out.name = None
    return out
