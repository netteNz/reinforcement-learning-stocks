#!/usr/bin/env python3
"""Foreign-market test of the `halfway` buy-back rule (.claude/plans/reentry-foreign-test.md).

Markets, start dates, rules and pass criteria were fixed before any run; see the plan. Runs `halfway`,
`plain` and holding once per market, applies the fixed verdict, and records the opening in opened.json.
A run with settings different from the recorded ones is refused.

Reads data/funds/french_daily.parquet and data/funds/foreign/*.parquet (or --funds-dir);
writes data/audit/reentry_foreign/ (or --out-dir).

Usage:
    .venv/Scripts/python scripts/reentry_foreign.py
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import date
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from reentry_test import (  # noqa: E402
    BOOT_BLOCK, BOOT_SEED, COST_BPS, N_BOOT, RULE_TEXT, TAX_DECIDING, TREND_DD_IMPROVEMENT, WINDOW, Period,
    Refused, _fmt_spells, _md, _pct, _pretax_curve, _sliced_position, block_bootstrap_cagr_diff, decades,
    first_day, rule_path, rule_row, spells, strategy_returns,
)

# ---------------------------------------------------------------------------
# Fixed before the run (the plan). Changing any of these after opening is refused.
# ---------------------------------------------------------------------------

MARKETS: Dict[str, Tuple[str, str]] = {  # label: (yahoo symbol, start date)
    "Japan": ("^N225", "1978-01-04"), "Canada": ("^GSPTSE", "1979-06-29"), "UK": ("^FTSE", "1984-01-03"),
    "Australia": ("^AORD", "1985-01-02"), "Hong Kong": ("^HSI", "1986-12-31"),
    "Germany": ("^GDAXI", "1987-12-30"), "France": ("^FCHI", "1990-03-01"),
}
END = "2026-10-30"
CANDIDATE = "halfway"
MIN_RETURN_EDGE = 0.003      # per market: halfway after-tax yearly return >= plain + 0.3 points ...
MAX_EXTRA_DRAWDOWN = 0.05    # ... and |mdd halfway| <= |mdd plain| + 5 points
MIN_WINS = 5                 # overall: at least 5 wins, and the mean difference >= MIN_RETURN_EDGE
SPLIT = "1993-03-01"         # reported only: before / from this date

START_REASON = {
    "Japan": "earlier years have stale prices (up to 18% of days unchanged; all of April 1972 at one value)",
    "Australia": "1984 is a part year with stale days",
}
DEFAULT_REASON = "first row of the index's history"

EDGE_DAYS = 10               # first / last kept row must lie within this many calendar days of start / END
MIN_SIDE_DAYS = 365          # split.csv: a side shorter than a year is skipped
SPELL_FALL_SHOWN = 0.25      # summary shows plain out-spells whose fall from the pre-sale high reached 25%

FUNDS_DIR = ROOT / "data" / "funds"
FOREIGN_DIR = FUNDS_DIR / "foreign"
OUT = ROOT / "data" / "audit" / "reentry_foreign"
FRENCH_FILE = "french_daily.parquet"
RULES_RUN = (CANDIDATE, "plain", "hold")
ROW_KEYS = ("cagr_after_sale", "cagr_before_sale", "cagr_pretax", "mdd", "mdd_pretax", "switches",
            "share_in_stocks", "probation_buys", "stop_outs", "short_term_share", "tax_paid")


def file_name(symbol: str) -> str:
    return symbol.replace("^", "_") + ".parquet"


def settings() -> dict:
    """Everything the verdict depends on; read at call time so a changed constant is detected."""
    return {
        "markets": {k: {"symbol": s, "start": d} for k, (s, d) in MARKETS.items()},
        "end": END, "candidate": CANDIDATE,
        "min_return_edge": MIN_RETURN_EDGE, "max_extra_drawdown": MAX_EXTRA_DRAWDOWN,
        "min_wins": MIN_WINS, "split": SPLIT,
        "tax": list(TAX_DECIDING), "cost_bps": COST_BPS,
    }

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _dates(df: pd.DataFrame, name: str) -> pd.DatetimeIndex:
    if "Date" not in df.columns:
        raise SystemExit(f"{name}: missing column Date")
    d = pd.to_datetime(df["Date"])
    if d.dt.tz is not None:
        raise SystemExit(f"{name}: Date must be tz-naive")
    idx = pd.DatetimeIndex(d.dt.normalize(), name="Date")
    if idx.has_duplicates:
        raise SystemExit(f"{name}: duplicate dates")
    if not idx.is_monotonic_increasing:
        raise SystemExit(f"{name}: dates are not sorted")
    return idx


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "Date" not in df.columns and df.index.name == "Date":
        df = df.reset_index()
    return df


def load_french_rf(funds_dir: Path) -> pd.Series:
    """US daily T-bill return (decimal) on US trading days. Only `rf` is used."""
    path = Path(funds_dir) / FRENCH_FILE
    if not path.exists():
        raise Refused(f"{path} is missing: run scripts/fetch_french.py first")
    df = _read(path)
    if "rf" not in df.columns:
        raise SystemExit(f"{path.name}: missing column rf")
    rf = pd.Series(df["rf"].astype(float).to_numpy(), index=_dates(df, path.name), name="rf")
    if rf.empty or not np.isfinite(rf.to_numpy()).all():
        raise SystemExit(f"{path.name}: empty, or NaN/inf in rf")
    return rf


def us_cash_level(rf: pd.Series) -> pd.Series:
    """T-bill level on US dates: L(t) = prod(1 + rf) up to and including t."""
    return (1.0 + rf).cumprod().rename("level")


def market_cash(dates: pd.DatetimeIndex, level: pd.Series) -> pd.Series:
    """Daily cash return on a market's own calendar: the US level forward-filled onto the market's dates,
    then level(t) / level(previous market day) - 1. US days the market was closed are compounded into its
    next session; a market session on a US holiday earns nothing extra. Row 0 is 0."""
    dates = pd.DatetimeIndex(dates)
    if dates[0] < level.index[0]:
        raise SystemExit(f"market date {dates[0].date()} is before the first US T-bill date {level.index[0].date()}")
    if dates[-1] > level.index[-1]:
        raise SystemExit(f"market date {dates[-1].date()} is after the last US T-bill date {level.index[-1].date()}")
    on = level.reindex(level.index.union(dates)).ffill().reindex(dates)
    cash = on / on.shift(1) - 1.0
    cash.iloc[0] = 0.0
    return cash.rename("cash")


def slice_close(df: pd.DataFrame, label: str, start: str, end: str) -> pd.Series:
    """Validated Close on [start, end]; the first kept row within EDGE_DAYS after start, the last within
    EDGE_DAYS before end."""
    if "Close" not in df.columns:
        raise SystemExit(f"{label}: missing column Close")
    close = pd.Series(df["Close"].astype(float).to_numpy(), index=_dates(df, label), name="Close")
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    close = close.loc[s:e]
    if close.empty:
        raise SystemExit(f"{label}: no rows between {start} and {end}")
    if (close.index[0] - s).days > EDGE_DAYS:
        raise SystemExit(f"{label}: first row on or after {start} is {close.index[0].date()}, "
                         f"more than {EDGE_DAYS} days after the start date")
    if (e - close.index[-1]).days > EDGE_DAYS:
        raise SystemExit(f"{label}: last row up to {end} is {close.index[-1].date()}, "
                         f"more than {EDGE_DAYS} days before the end date")
    v = close.to_numpy()
    if not (np.isfinite(v).all() and (v > 0).all()):
        raise SystemExit(f"{label}: Close has NaN, inf or non-positive values between {start} and {end}")
    if len(close) <= WINDOW + 1:
        raise SystemExit(f"{label}: only {len(close)} rows; the {WINDOW}-row average needs more")
    return close


def build_period(label: str, close: pd.Series, level: pd.Series) -> Period:
    """Row 0 is the start row (level 1.0, zero returns). All return is price return (div_yield 0)."""
    index = (close / close.iloc[0]).rename(None)
    ret = close.pct_change()
    ret.iloc[0] = 0.0
    stock = pd.DataFrame({"price": ret.to_numpy(), "div_yield": 0.0, "total": ret.to_numpy()}, index=close.index)
    return Period(label, index, stock, market_cash(close.index, level), close.index[-1])


def load_markets(funds_dir: Path, level: pd.Series) -> Dict[str, Period]:
    foreign = Path(funds_dir) / "foreign"
    paths = {k: foreign / file_name(s) for k, (s, _) in MARKETS.items()}
    missing = [p.name for p in paths.values() if not p.exists()]
    if missing:
        raise Refused(f"missing in {foreign}: {', '.join(missing)}: run scripts/fetch_foreign.py first")
    return {k: build_period(k, slice_close(_read(paths[k]), k, MARKETS[k][1], END), level) for k in MARKETS}

# ---------------------------------------------------------------------------
# Verdict (pure)
# ---------------------------------------------------------------------------

def market_result(cand: Mapping, plain: Mapping) -> Dict[str, object]:
    """Per-market win test on after-tax figures (as rule_row returns them). Boundaries inclusive."""
    diff = float(cand["cagr_after_sale"]) - float(plain["cagr_after_sale"])
    return_ok = bool(diff >= MIN_RETURN_EDGE)
    drawdown_ok = bool(abs(cand["mdd"]) <= abs(plain["mdd"]) + MAX_EXTRA_DRAWDOWN)
    return {"diff": diff, "return_ok": return_ok, "drawdown_ok": drawdown_ok, "win": return_ok and drawdown_ok}


def verdict(results: Sequence[Mapping]) -> Dict[str, object]:
    """Overall test over per-market results (each with `diff` and `win`)."""
    wins = int(sum(bool(r["win"]) for r in results))
    # fmean sums exactly (fsum): seven diffs of exactly 0.003 average to 0.003, not 0.0029999999999999996.
    mean_diff = statistics.fmean(float(r["diff"]) for r in results)
    wins_ok, mean_ok = wins >= MIN_WINS, mean_diff >= MIN_RETURN_EDGE
    return {"wins": wins, "n_markets": len(results), "wins_ok": bool(wins_ok), "mean_diff": float(mean_diff),
            "mean_ok": bool(mean_ok), "verdict": "PASS" if wins_ok and mean_ok else "FAIL"}

# ---------------------------------------------------------------------------
# Per-market run
# ---------------------------------------------------------------------------

def dd_cut_vs_hold(rule: Mapping, hold: Mapping) -> bool:
    return bool(abs(rule["mdd"]) <= (1.0 - TREND_DD_IMPROVEMENT) * abs(hold["mdd"]))


def split_rows(label: str, curves: Mapping[str, pd.Series]) -> List[Dict[str, object]]:
    """Pre-tax yearly return before SPLIT and from SPLIT on, as slices of the full-period curves (the
    'from' side's base is the last close before SPLIT). A side under MIN_SIDE_DAYS is skipped."""
    idx = next(iter(curves.values())).index
    sp = pd.Timestamp(SPLIT)
    before = idx[idx < sp]
    sides = []
    if len(before) >= 2:
        sides.append((f"before {SPLIT}", idx[0], before[-1]))
    if (idx >= sp).any():
        sides.append((f"from {SPLIT}", before[-1] if len(before) else idx[0], idx[-1]))
    rows = []
    for side, a, b in sides:
        if (b - a).days < MIN_SIDE_DAYS:
            continue
        row: Dict[str, object] = {"market": label, "side": side, "from": a.date().isoformat(),
                                  "to": b.date().isoformat()}
        for name, eq in curves.items():
            row[f"cagr_{name}"] = float((eq.loc[b] / eq.loc[a]) ** (365.25 / (b - a).days) - 1.0)
        rows.append(row)
    return rows


def run_market(period: Period) -> Dict[str, object]:
    paths = {"plain": rule_path(period, "plain"), CANDIDATE: rule_path(period, CANDIDATE)}
    d0 = first_day(paths)
    rows = {CANDIDATE: rule_row(period, CANDIDATE, paths[CANDIDATE], d0, TAX_DECIDING),
            "plain": rule_row(period, "plain", paths["plain"], d0, TAX_DECIDING),
            "hold": rule_row(period, "hold", None, d0, TAX_DECIDING)}
    res = market_result(rows[CANDIDATE], rows["plain"])
    pos = {CANDIDATE: _sliced_position(period, paths[CANDIDATE], d0),
           "plain": _sliced_position(period, paths["plain"], d0), "hold": _sliced_position(period, None, d0)}
    curves = {k: _pretax_curve(period, p) for k, p in pos.items()}

    wide: Dict[str, object] = {"market": period.name, "symbol": MARKETS[period.name][0],
                               "data_start": period.index.index[0].date().isoformat(),
                               "start": d0.date().isoformat(), "end": period.end.date().isoformat()}
    for r in RULES_RUN:
        wide.update({f"{r}_{k}": rows[r][k] for k in ROW_KEYS})
    wide.update(res)
    wide[f"{CANDIDATE}_dd_cut_vs_hold"] = dd_cut_vs_hold(rows[CANDIDATE], rows["hold"])
    wide["plain_dd_cut_vs_hold"] = dd_cut_vs_hold(rows["plain"], rows["hold"])

    stock = period.stock["price"] + period.stock["div_yield"]  # what simulate_taxable earns at 0/0
    rc = strategy_returns(stock, period.cash, pos[CANDIDATE])
    rp = strategy_returns(stock, period.cash, pos["plain"])
    point, lo, hi = block_bootstrap_cagr_diff(rc, rp, d0, BOOT_BLOCK, N_BOOT, BOOT_SEED)
    boot = {"market": period.name, "candidate": CANDIDATE, "start": d0.date().isoformat(),
            "end": period.end.date().isoformat(), "n_days": len(rc), "diff_pretax_cagr": point,
            "lo_95": lo, "hi_95": hi, "block": BOOT_BLOCK, "n_boot": N_BOOT, "seed": BOOT_SEED}

    dec = decades(period, {"cand": curves[CANDIDATE], "plain": curves["plain"], "hold": curves["hold"]})
    dec = dec.rename(columns={"period": "market"})
    sp = spells(period, paths["plain"], paths[CANDIDATE], CANDIDATE, d0).rename(columns={"period": "market"})
    split = split_rows(period.name, {"cand": curves[CANDIDATE], "plain": curves["plain"], "hold": curves["hold"]})
    return {"rows": rows, "wide": wide, "boot": boot, "decades": dec, "spells": sp, "split": split}

# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def _read_json(path: Path) -> Optional[dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def check_gate(out_dir: Path) -> Optional[dict]:
    """Refuse if opened.json records different settings; returns the previous record (or None)."""
    prev = _read_json(Path(out_dir) / "opened.json")
    cur = json.loads(json.dumps(settings()))  # compare in JSON form (tuples -> lists)
    if prev is not None and prev.get("settings") != cur:
        changed = sorted(k for k in set(cur) | set(prev.get("settings") or {})
                         if (prev.get("settings") or {}).get(k) != cur.get(k))
        raise Refused(f"the foreign test was already opened on {prev.get('opened')} with different settings "
                      f"(changed: {', '.join(changed) or 'settings missing'}); refusing to run. Nothing was written.")
    return prev

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _pts(x: float) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x * 100:+.2f} pts"


def _yn(x: bool) -> str:
    return "yes" if bool(x) else "no"


def market_table(df: pd.DataFrame) -> pd.DataFrame:
    c = CANDIDATE
    return pd.DataFrame({
        "market": df["market"], "period": [f"{a}..{b}" for a, b in zip(df["start"], df["end"])],
        f"{c} after tax": df[f"{c}_cagr_after_sale"].map(lambda x: _pct(x, 2)),
        "plain after tax": df["plain_cagr_after_sale"].map(lambda x: _pct(x, 2)),
        "hold after tax": df["hold_cagr_after_sale"].map(lambda x: _pct(x, 2)),
        "difference": df["diff"].map(_pts),
        f"{c} max dd": df[f"{c}_mdd"].map(_pct), "plain max dd": df["plain_mdd"].map(_pct),
        "hold max dd": df["hold_mdd"].map(_pct),
        "win": df["win"].map(_yn),
    })


def _condition_lines(v: Mapping) -> List[str]:
    return [
        f"- Wins: {v['wins']} of {v['n_markets']} markets (needs at least {MIN_WINS}): "
        f"**{'met' if v['wins_ok'] else 'not met'}**.",
        f"- Mean after-tax difference across the {v['n_markets']} markets: {_pts(v['mean_diff'])} "
        f"(needs at least {_pts(MIN_RETURN_EDGE)}): **{'met' if v['mean_ok'] else 'not met'}**.",
    ]


def _rules_section() -> List[str]:
    mk = pd.DataFrame({
        "market": list(MARKETS), "index": [f"`{s}`" for s, _ in MARKETS.values()],
        "data from": [d for _, d in MARKETS.values()],
        "why that date": [START_REASON.get(k, DEFAULT_REASON) for k in MARKETS],
    })
    c = CANDIDATE
    return [
        "## Rules set before the run", "",
        f"Markets and start dates (set from data-quality checks only, before any rule was run). Daily `Close` in "
        f"local currency from the start date to {END}. Each rule's test period starts on the first day the "
        f"`plain` position is defined (the first month-end with a {WINDOW}-row average, plus one row).", "",
        _md(mk), "",
        f"Selling is the same for both rules: on each month's last trading day, if the index closes at or below "
        f"its {WINDOW}-day average, sell at the next day's close and hold cash. While out, the buy-back test is "
        f"checked every day and fills at the next day's close. All windows count trading rows.", "",
        f"- `plain`: buy back on {RULE_TEXT['plain']}.",
        f"- `{c}`: buy back on {RULE_TEXT[c]}; it also buys back whenever `plain`'s condition holds. A buy-back "
        f"while the close is still at or below the {WINDOW}-day average is on probation: the month-end sell check "
        f"is paused, a close below the lowest close since the sale sells at the next close (stop-out), and "
        f"probation ends at the first month-end close above the average.", "",
        f"Per market, `{c}` wins if both hold (after tax, return after the final sale):",
        f"1. its yearly return is at least {MIN_RETURN_EDGE * 100:.1f} points above `plain`'s;",
        f"2. its max drawdown is no more than {MAX_EXTRA_DRAWDOWN * 100:.0f} points deeper than `plain`'s.", "",
        f"Overall PASS needs both: wins in at least {MIN_WINS} of the {len(MARKETS)} markets, and the mean "
        f"after-tax return difference across all {len(MARKETS)} markets at least {MIN_RETURN_EDGE * 100:+.1f} "
        f"points. Anything else is FAIL. Boundaries are inclusive. No other rule or parameter is run on this data.",
        "",
        f"Costs {COST_BPS:g} bp per switch. Tax at {TAX_DECIDING[0]:.0%} ordinary / {TAX_DECIDING[1]:.0%} "
        f"long-term as a common yardstick: T-bill interest at the ordinary rate, sales by holding period "
        f"(> 365 days long-term), losses carried forward; pre-tax figures are reported beside. Cash is the US "
        f"T-bill (Ken French daily `rf`) for every market, compounded between each market's own trading days. "
        f"No dividends except Germany (`^GDAXI` is a total-return index); all return is treated as price gain.", "",
    ]


def write_summary(out_dir: Path, df: pd.DataFrame, v: Mapping, opened: Mapping, split: pd.DataFrame,
                  boot: pd.DataFrame, sp: pd.DataFrame, dec: pd.DataFrame) -> None:
    c = CANDIDATE
    lines = [f"# Buy-back rule `{c}` on foreign markets", "",
             f"Run {opened['last_run']} (opened {opened['opened']}); data end {END}. "
             f"Plan: `.claude/plans/reentry-foreign-test.md`.", ""]
    lines += _rules_section()
    lines += ["## Results by market", "",
              f"After tax at {TAX_DECIDING[0]:.0%}/{TAX_DECIDING[1]:.0%}, yearly return after the final sale; "
              f"max drawdown on the after-tax value. Difference = `{c}` minus `plain`. Figures are rounded for "
              f"display; the tests use the unrounded values in markets.csv.", "",
              _md(market_table(df)), ""]
    lines += _condition_lines(v) + ["", f"**Verdict: {v['verdict']}**", ""]

    lines += ["## Reported only (decides nothing)", "",
              "### Pre-tax returns, drawdown against holding, activity", "",
              f"'Cut vs hold' = after-tax max drawdown at least {TREND_DD_IMPROVEMENT:.0%} smaller than holding's.", ""]
    lines += [_md(pd.DataFrame({
        "market": df["market"],
        f"{c} pre-tax": df[f"{c}_cagr_pretax"].map(lambda x: _pct(x, 2)),
        "plain pre-tax": df["plain_cagr_pretax"].map(lambda x: _pct(x, 2)),
        "hold pre-tax": df["hold_cagr_pretax"].map(lambda x: _pct(x, 2)),
        f"{c} cut vs hold": df[f"{c}_dd_cut_vs_hold"].map(_yn), "plain cut vs hold": df["plain_dd_cut_vs_hold"].map(_yn),
        f"switches {c} / plain": [f"{a} / {b}" for a, b in zip(df[f"{c}_switches"], df["plain_switches"])],
        f"time in stocks {c} / plain": [f"{_pct(a)} / {_pct(b)}" for a, b in
                                        zip(df[f"{c}_share_in_stocks"], df["plain_share_in_stocks"])],
        f"{c} probation buys / stop-outs": [f"{a} / {b}" for a, b in
                                            zip(df[f"{c}_probation_buys"], df[f"{c}_stop_outs"])],
    })), ""]

    lines += [f"### Before and after {SPLIT} (pre-tax)", "",
              "Slices of the full-period pre-tax curves; the later side starts from the last close before the split. "
              "A side with less than a year of data is left out.", ""]
    if len(split):
        lines += [_md(pd.DataFrame({
            "market": split["market"], "side": split["side"],
            "span": [f"{a}..{b}" for a, b in zip(split["from"], split["to"])],
            c: split["cagr_cand"].map(lambda x: _pct(x, 2)), "plain": split["cagr_plain"].map(lambda x: _pct(x, 2)),
            "hold": split["cagr_hold"].map(lambda x: _pct(x, 2)),
        })), ""]
    else:
        lines += ["(none)", ""]

    lines += [f"### Uncertainty: pre-tax yearly return, `{c}` minus `plain`", "",
              f"95% moving-block bootstrap on paired daily strategy returns ({BOOT_BLOCK}-row blocks, {N_BOOT} "
              f"replicates, seed {BOOT_SEED}, the same rows drawn for both).", ""]
    lines += [_md(pd.DataFrame({
        "market": boot["market"], "span": [f"{a}..{b}" for a, b in zip(boot["start"], boot["end"])],
        "difference": boot["diff_pretax_cagr"].map(_pts),
        "95% interval": [f"[{a * 100:+.2f}, {b * 100:+.2f}] pts" for a, b in zip(boot["lo_95"], boot["hi_95"])],
    })), ""]

    lines += [f"### Out-spells of `plain` with a fall of at least {SPELL_FALL_SHOWN:.0%} from the pre-sale high", "",
              f"Levels are the price index scaled to 1.0 on each market's start row. 'Candidate below plain' is how "
              f"far below (+) or above (-) `plain`'s buy-back level `{c}`'s last buy-back of the spell was. "
              f"All spells are in spells.csv.", ""]
    deep = sp[sp["fall_from_pre_high"] <= -SPELL_FALL_SHOWN] if len(sp) else sp
    if len(deep):
        t = _fmt_spells(deep.reset_index(drop=True))
        t.insert(0, "market", deep["market"].to_numpy())
        lines += [_md(t), ""]
    else:
        lines += ["(none)", ""]

    lines += ["### By decade (pre-tax, slices of the full-period runs)", ""]
    dfmt = pd.DataFrame({"market": dec["market"], "decade": dec["decade"]})
    for k, name in (("cand", c), ("plain", "plain"), ("hold", "hold")):
        dfmt[f"return {name}"] = dec[f"cagr_{k}"].map(lambda x: _pct(x, 2))
    for k, name in (("cand", c), ("plain", "plain"), ("hold", "hold")):
        dfmt[f"max dd {name}"] = dec[f"mdd_{k}"].map(_pct)
    lines += [_md(dfmt), ""]

    lines += ["## Limits", "",
              "- These markets fall together with the US in global crashes (1987, 2000-02, 2008, 2020), so they are "
              "not seven independent tests. Japan after 1990 is the most different path.",
              "- US T-bills stand in for local cash; it affects both rules, `halfway` slightly less because it is out "
              "of the market less.",
              "- Missing dividends penalise time in the market, so they work slightly against `halfway`.",
              "- The test spans the late 1970s to 2026, which overlaps in time with the US years already seen, but "
              "on different markets.",
              "- Germany's index (`^GDAXI`) includes dividends; the other six are price-only.",
              f"- Windows count rows ({WINDOW}-row average, 252-row look-back), not calendar days; these markets "
              f"trade about 246 to 255 days a year.",
              "- Japan starts in 1978 because earlier prices are stale.", ""]
    (Path(out_dir) / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def run(funds_dir: Path, out_dir: Path) -> Dict[str, object]:
    out_dir = Path(out_dir)
    prev = check_gate(out_dir)                      # before reading any data
    level = us_cash_level(load_french_rf(funds_dir))
    periods = load_markets(funds_dir, level)        # refuses if any file is missing

    results = {k: run_market(p) for k, p in periods.items()}
    df = pd.DataFrame([r["wide"] for r in results.values()])
    v = verdict([r["wide"] for r in results.values()])
    split = pd.DataFrame([row for r in results.values() for row in r["split"]],
                         columns=["market", "side", "from", "to", "cagr_cand", "cagr_plain", "cagr_hold"])
    boot = pd.DataFrame([r["boot"] for r in results.values()])
    sp = pd.concat([r["spells"] for r in results.values()], ignore_index=True)
    dec = pd.concat([r["decades"] for r in results.values()], ignore_index=True)

    today = date.today().isoformat()
    opened = {
        "opened": prev["opened"] if prev else today, "last_run": today,
        "verdict": v["verdict"], "first_verdict": prev.get("first_verdict", prev.get("verdict")) if prev else v["verdict"],
        "wins": v["wins"], "n_markets": v["n_markets"], "mean_diff": v["mean_diff"],
        "wins_ok": v["wins_ok"], "mean_ok": v["mean_ok"],
        "markets": {r["market"]: {"start": r["start"], "end": r["end"], "diff": r["diff"], "win": r["win"]}
                    for r in df.to_dict("records")},
        "settings": settings(),
    }
    if prev and opened["first_verdict"] != v["verdict"]:
        print(f"WARNING: verdict {v['verdict']} differs from the first recorded verdict {opened['first_verdict']}")

    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "markets.csv", index=False)
    split.to_csv(out_dir / "split.csv", index=False)
    dec.to_csv(out_dir / "decades.csv", index=False)
    boot.to_csv(out_dir / "bootstrap.csv", index=False)
    sp.to_csv(out_dir / "spells.csv", index=False)
    _write_json(out_dir / "opened.json", opened)
    write_summary(out_dir, df, v, opened, split, boot, sp, dec)

    print(market_table(df).to_string(index=False))
    print()
    for line in _condition_lines(v):
        print(line.replace("**", ""))
    print(f"\nForeign test ({CANDIDATE} vs plain): {v['verdict']}")
    return v


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--funds-dir", type=Path, default=FUNDS_DIR,
                    help="folder holding french_daily.parquet and foreign/ (default data/funds)")
    ap.add_argument("--out-dir", type=Path, default=OUT, help="output directory (default data/audit/reentry_foreign)")
    args = ap.parse_args(argv)
    pd.set_option("display.width", 240)
    run(args.funds_dir, args.out_dir)


if __name__ == "__main__":
    main()
