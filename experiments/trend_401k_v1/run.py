"""Score the fixed and learned sell/buy rules against holding and an equal-risk plain mix.

Usage: python -m experiments.trend_401k_v1.run
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn

from experiments.trend_401k_v1 import strategy as st
from src.portfolio_policy import load_cpi

OUT = Path(__file__).resolve().parent
SPLIT = "1993-02-26"
MIXES = (0.7, 0.8)
MIN_MARKETS = 5
RULES = ("fixed", "learned")
DEPTHS = ((-0.10, "under 10%"), (-0.20, "10% to 20%"), (-np.inf, "over 20%"))


def _level(stock: pd.Series) -> pd.Series:
    return (1.0 + stock).cumprod()


def _month_end_on_or_after(dates: pd.DatetimeIndex, day: str | pd.Timestamp) -> pd.Timestamp:
    ends = dates[st.month_ends(dates)]
    return ends[ends >= pd.Timestamp(day)][0]


def score_period(
    label: dict[str, object], frame: pd.DataFrame, sleeve: pd.Series, k: dict[int, float], cpi: pd.Series,
    start_plain: pd.Timestamp, start_held: pd.Timestamp, end: pd.Timestamp,
) -> list[dict[str, object]]:
    """Both comparisons, for each mix. Older US data starts later against the plain mix, which needs history."""
    rows = []
    for w in MIXES:
        weights = {y: w * v for y, v in k.items()}
        for versus, start in (("plain", start_plain), ("held", start_held)):
            rule = st.run_account(sleeve, frame["bonds"], w, cpi, start, end)
            other = st.run_account(frame["stock"], frame["bonds"], weights if versus == "plain" else w, cpi, start, end)
            checks = st.beats_plain(rule, other) if versus == "plain" else st.beats_holding(rule, other, w)
            gap, lo, hi = st.bootstrap_gap(rule.unit, other.unit)
            row = {
                **label, "mix": f"{w:.0%} stocks", "versus": versus, "start": start.date(), "end": end.date(),
                "rule_irr": rule.irr, "other_irr": other.irr, "rule_drop": rule.max_drawdown, "other_drop": other.max_drawdown,
                "rule_vol": rule.vol, "other_vol": other.vol, "rule_multiple": rule.final_multiple,
                "other_multiple": other.final_multiple, "rule_account_drop": rule.account_drawdown,
                "other_account_drop": other.account_drawdown, "growth_gap": gap, "gap_lo": lo, "gap_hi": hi,
                **checks, "pass": all(checks.values()),
            }
            if versus == "plain":
                row |= _hindsight_mix(frame, rule.vol, w, cpi, start, end)
            rows.append(row)
    return rows


def _hindsight_mix(frame: pd.DataFrame, vol: float, w: float, cpi: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> dict[str, float]:
    """The constant plain mix whose full-period volatility equals the rule's. Uses hindsight; reported only."""
    lo, hi = 0.0, 1.0
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        acct = st.run_account(frame["stock"], frame["bonds"], mid, cpi, start, end)
        lo, hi = (mid, hi) if acct.vol < vol else (lo, mid)
    return {"hindsight_stocks": mid, "hindsight_irr": acct.irr, "hindsight_drop": acct.max_drawdown}


def windows(frame: pd.DataFrame, sleeve: pd.Series, k: dict[int, float], cpi: pd.Series, first: int) -> list[dict[str, object]]:
    dates, w, rows = pd.DatetimeIndex(frame.index), 0.7, []
    ends = pd.Series(dates[st.month_ends(dates)])
    january = {d.year: d for d in ends if d.month == 1}
    for years in (10, 15):
        for y in range(first, max(january) - years + 1):
            a, b = january[y], january[y + years]
            irr = {
                "rule_irr": st.run_account(sleeve, frame["bonds"], w, cpi, a, b).irr,
                "plain_irr": st.run_account(frame["stock"], frame["bonds"], {i: w * v for i, v in k.items()}, cpi, a, b).irr,
                "held_irr": st.run_account(frame["stock"], frame["bonds"], w, cpi, a, b).irr,
            }
            rows.append({"years": years, "start_year": y, **irr})
    return rows


def evaluate(us: pd.DataFrame, foreign: dict[str, pd.DataFrame], cpi: pd.Series, tick: Callable[[str], None]) -> dict[str, pd.DataFrame]:
    stock, cash, level = us["stock"], us["cash"], _level(us["stock"])
    dates, last = pd.DatetimeIndex(us.index), us.index[-1]
    positions, sleeves = {}, {}
    for pair in st.PAIRS:
        positions[pair] = st.pair_position(level, pair)
        sleeves[pair] = st.sleeve_returns(stock, cash, positions[pair])
        tick(f"US rule {pair}")

    choices = st.learn_choices(sleeves, cash, st.FIRST_LEARNED_YEAR, last.year)
    tick("yearly learning")
    pos = {"fixed": positions[st.FIXED_PAIR], "learned": st.stitch(positions, choices)}
    sleeve = {r: st.sleeve_returns(stock, cash, p) for r, p in pos.items()}
    first_k = {"fixed": sleeves[st.FIXED_PAIR].first_valid_index().year + st.K_YEARS + 1, "learned": st.FIRST_LEARNED_YEAR}
    k = {
        "fixed": {y: st.risk_ratio(sleeves[st.FIXED_PAIR], stock, y) for y in range(first_k["fixed"], last.year + 1)},
        "learned": {y: st.risk_ratio(sleeves[p], stock, y) for y, p in choices.items()},
    }

    split = pd.Timestamp(SPLIT)
    result, trades, wins = [], [], []
    for rule in RULES:
        begin = _month_end_on_or_after(dates, sleeve[rule].first_valid_index())
        start_plain = max(begin, _month_end_on_or_after(dates, f"{first_k[rule] - 1}-12-01"))
        result += score_period({"rule": rule, "market": "US older"}, us, sleeve[rule], k[rule], cpi, start_plain, begin, split)
        result += score_period({"rule": rule, "market": "US recent"}, us, sleeve[rule], k[rule], cpi, split, split, last)
        trades.append(st.round_trips(stock, cash, pos[rule]).assign(rule=rule))
        wins += [{"rule": rule, **r} for r in windows(us, sleeve[rule], k[rule], cpi, start_plain.year + (start_plain.month > 1))]
        tick(f"US {rule}")

    for market, frame in foreign.items():
        lv, fdates = _level(frame["stock"]), pd.DatetimeIndex(frame.index)
        years = {y: p for y, p in choices.items() if y >= fdates[0].year}
        local = {
            "fixed": st.pair_position(lv, st.FIXED_PAIR),
            "learned": st.stitch({p: st.pair_position(lv, p) for p in set(years.values())}, years),
        }
        for rule in RULES:
            s = st.sleeve_returns(frame["stock"], frame["cash"], local[rule])
            begin = _month_end_on_or_after(fdates, s.first_valid_index())
            result += score_period({"rule": rule, "market": market}, frame, s, k[rule], cpi, begin, begin, fdates[-1])
        tick(market)

    pairs = []
    eras = {"1927 to 1993": (None, SPLIT), "1993 to 2026": (SPLIT, None)}
    for pair in st.PAIRS:
        for era, (a, b) in eras.items():
            p = positions[pair].loc[a:b].dropna()
            r = sleeves[pair].loc[p.index].dropna()
            n = (p.index[-1] - p.index[0]).days / 365.25
            pairs.append({
                "pair": pair, "era": era, **st.counter(st.round_trips(stock, cash, p), n), "sharpe": st.sharpe(r, cash),
                "yearly_return": float((1 + r).prod() ** (1 / n) - 1), "worst_drop": st._drawdown((1 + r).cumprod().to_numpy()),
            })

    all_trades = pd.concat(trades, ignore_index=True)
    all_trades["fall"] = [next(n for d, n in DEPTHS if x > d) for x in all_trades["worst_while_out"]]
    all_trades["era"] = np.where(all_trades["sold"] < split, "1927 to 1993", "1993 to 2026")
    depth = [
        {"rule": r, "era": e, "fall": f, **st.counter(g, 1.0), "total_edge": float(np.expm1(np.log1p(g.loc[g["closed"], "edge"]).sum()))}
        for (r, e, f), g in all_trades.groupby(["rule", "era", "fall"])
    ]
    table = pd.DataFrame(result)
    return {
        "comparisons": table, "verdict": verdict(table), "pairs": pd.DataFrame(pairs), "trades": all_trades,
        "depth": pd.DataFrame(depth).drop(columns="edge_per_year"), "windows": pd.DataFrame(wins),
        "choices": pd.DataFrame({"year": list(choices), "pair": list(choices.values()), "k": [k["learned"][y] for y in choices]}),
    }


def verdict(table: pd.DataFrame) -> pd.DataFrame:
    """Only the 70/30 mix decides."""
    main = table.loc[table["mix"] == f"{MIXES[0]:.0%} stocks"]
    rows = []
    for rule, g in main.groupby("rule"):
        ok = g.groupby("market")["pass"].all()
        abroad = ok.drop(["US older", "US recent"])
        rows.append({
            "rule": rule, "us_older": bool(ok["US older"]), "us_recent": bool(ok["US recent"]), "foreign_passes": int(abroad.sum()),
            "foreign_markets": len(abroad), "pass": bool(ok["US older"] and ok["US recent"] and abroad.sum() >= MIN_MARKETS),
        })
    return pd.DataFrame(rows)


def main() -> None:
    from experiments.trend_401k_v1.data import load_foreign, load_us  # Needs local fund files.

    console = Console()
    us = load_us()
    foreign = load_foreign(us["cash"])
    columns = (TextColumn("{task.description:28s}"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(), TimeRemainingColumn())
    with Progress(*columns, console=console) as progress:
        task = progress.add_task("starting", total=len(st.PAIRS) + 1 + len(RULES) + len(foreign))
        tables = evaluate(us, foreign, load_cpi(), lambda name: progress.update(task, advance=1, description=name))
    for name, table in tables.items():
        table.round(6).to_csv(OUT / f"{name}.csv", index=False)
    console.print(tables["verdict"].to_string(index=False))
    console.print(f"Tables written to {OUT}")


if __name__ == "__main__":
    main()
