#!/usr/bin/env python3
"""Buy-back rule test for the month-end 200-day trend rule (.claude/plans/reentry-rule-test.md).

Rules, selection rule and pass criteria were fixed before any run; see the plan.

Stages (each is a separate invocation; summary.md is rebuilt from whatever stages have run):
  1. default         Selection on seen data (spliced VTSMX/VTI, 1993-03 onward), after tax at 24/15.
  2. --open-holdout  The unseen test (Ken French daily market and T-bill, 1926-07..1993-02), run ONCE,
                     candidate only, against plain and holding. Refused without a selection candidate.
  3. --detail        Only after a recorded PASS. Reported; decides nothing.

Reads data/funds/ (or --funds-dir); writes data/audit/reentry/ (or --out-dir).

Usage:
    .venv/Scripts/python scripts/reentry_test.py
    .venv/Scripts/python scripts/reentry_test.py --open-holdout
    .venv/Scripts/python scripts/reentry_test.py --detail
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from fund_backtests import (  # noqa: E402
    COST_BPS, IRX, MAX_GAP_POINTS, MIN_CORR, PAIRS, TAX_DECIDING, TAX_SENSITIVITY, TREND_DD_IMPROVEMENT,
    TREND_WINDOW, _md, _pct, aligned, calendar_with_start, data_end, splice_check,
)
from src.fund_backtest import (  # noqa: E402
    FUNDS_DIR, RULES, cagr, cash_returns, fund_path, load_fund, max_drawdown, metrics, reentry_path,
    simulate_mix, simulate_taxable,
)

OUT = ROOT / "data" / "audit" / "reentry"
TREND_CSV = ROOT / "data" / "audit" / "fund_backtests" / "trend.csv"  # sanity reference for `plain`
FRENCH_FILE = "french_daily.parquet"

# Pass criteria (fixed before the run).
MIN_RETURN_EDGE = 0.003      # candidate after-tax yearly return >= plain + 0.3 points
MAX_EXTRA_DRAWDOWN = 0.05    # |mdd candidate| <= |mdd plain| + 5 points
# The third criterion and the selection filter: |mdd| <= (1 - TREND_DD_IMPROVEMENT) * |mdd hold|.

# SEEN_START is derived, not fixed: the first day the plain position is defined on the seen index.
HOLDOUT_END = "1993-02-26"
FRENCH_START_ROW = "1926-06-30"  # synthetic start row (level 1.0, zero returns) before the first French day

WINDOW = TREND_WINDOW
PARAMS: Dict[str, float] = {"fast_window": 50, "bounce": 0.10, "retrace": 0.5, "lookback": 252}
NEIGHBOURS: Dict[str, Optional[Tuple[str, List[float]]]] = {
    "daily200": None, "ma50": ("fast_window", [40, 60]), "bounce10": ("bounce", [0.05, 0.15]),
    "halfway": ("retrace", [0.33, 0.67]),
}
PARAM_OF_RULE = {"ma50": "fast_window", "bounce10": "bounce", "halfway": "retrace"}

BOOT_BLOCK = 63
N_BOOT = 2000
BOOT_SEED = 0
SPELL_FALL_SHOWN = 0.15      # summary shows plain out-spells whose fall from pre_high reached 15%
MIX = (0.6, 0.4)             # stocks / bonds

RULE_TEXT = {
    "plain": "a month-end close above the 200-day average (today's rule; the benchmark)",
    "daily200": "any daily close above the 200-day average",
    "ma50": "a close above its 50-day average",
    "bounce10": "a close at least 10% above the lowest close since the sale",
    "halfway": "a close that has regained at least half the fall from the highest close in the 252 days "
               "up to the sale decision to the lowest close since the sale",
}


@dataclass
class Period:
    name: str               # "seen" / "unseen"
    index: pd.Series        # total-return level; row 0 is the start row
    stock: pd.DataFrame     # price, div_yield, total (row 0 zeros)
    cash: pd.Series         # daily T-bill return on the same calendar
    end: pd.Timestamp


class Refused(SystemExit):
    """A gating refusal: a clear message, no traceback."""

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _is_default_funds(funds_dir: Path) -> bool:
    return Path(funds_dir).resolve() == FUNDS_DIR.resolve()


def load_raw(funds_dir: Path) -> Tuple[Dict[str, pd.DataFrame], pd.Series]:
    """fund_backtests.load_all with an explicit directory (that function reads its module-level FUNDS_DIR)."""
    funds_dir = Path(funds_dir)
    syms = [s for pair in PAIRS.values() for s in pair] + [IRX]
    missing = [fund_path(s, funds_dir).name for s in syms if not fund_path(s, funds_dir).exists()]
    if not funds_dir.is_dir() or missing:
        what = f"{funds_dir} is missing" if not funds_dir.is_dir() else f"missing in {funds_dir}: {', '.join(missing)}"
        raise SystemExit(f"{what}: run scripts/fetch_funds.py first")
    raw = {s: load_fund(s, funds_dir) for s in syms if s != IRX}
    return raw, load_fund(IRX, funds_dir)["Close"]


def load_seen(funds_dir: Path):
    """US stocks exactly as fund_backtests.run_trend builds them: spliced VTSMX/VTI, a 1.0 start row on
    the fund's first date, total-return index, cash from ^IRX; truncated at data_end."""
    raw, irx = load_raw(funds_dir)
    end = data_end(raw)
    assets, overlap = splice_check(raw, end)
    bad = overlap[overlap["ok"] != "yes"]
    if len(bad):
        raise SystemExit(f"STOP: splice check failed for {', '.join(bad['asset'])} "
                         f"(monthly corr < {MIN_CORR} or yearly gap > {MAX_GAP_POINTS} points)")
    us_asset = assets["us"]
    us = us_asset.returns.loc[:end]
    cal = calendar_with_start(us, us_asset.first_date)
    cash = cash_returns(irx, cal)
    index = pd.concat([pd.Series([1.0], index=[us_asset.first_date]), (1.0 + us["total"]).cumprod()])
    us = pd.concat([pd.DataFrame({"total": [0.0], "price": [0.0], "div_yield": [0.0]},
                                 index=[us_asset.first_date]), us])
    return Period("seen", index, us[["price", "div_yield", "total"]], cash, end), assets, irx


def load_unseen(funds_dir: Path) -> Period:
    path = Path(funds_dir) / FRENCH_FILE
    if not path.exists():
        raise Refused(f"{path} is missing: run scripts/fetch_french.py first")
    df = pd.read_parquet(path)
    if "Date" not in df.columns and df.index.name == "Date":
        df = df.reset_index()
    missing = [c for c in ("Date", "mkt", "rf") if c not in df.columns]
    if missing:
        raise SystemExit(f"{path.name}: missing columns {missing}")
    d = pd.to_datetime(df["Date"])
    if d.dt.tz is not None:
        raise SystemExit(f"{path.name}: Date must be tz-naive")
    df = pd.DataFrame({"mkt": df["mkt"].astype(float).to_numpy(), "rf": df["rf"].astype(float).to_numpy()},
                      index=pd.DatetimeIndex(d.dt.normalize(), name="Date")).sort_index()
    if df.index.duplicated().any():
        raise SystemExit(f"{path.name}: duplicate dates")
    df = df.loc[:pd.Timestamp(HOLDOUT_END)]
    start, end = pd.Timestamp(FRENCH_START_ROW), pd.Timestamp(HOLDOUT_END)
    if df.empty or df.index[0] <= start:
        raise SystemExit(f"{path.name}: must start after {FRENCH_START_ROW}")
    if df.index[-1] != end:
        raise SystemExit(f"{path.name}: last row up to {HOLDOUT_END} is {df.index[-1].date()}, expected {HOLDOUT_END}")
    if not np.isfinite(df.to_numpy()).all():
        raise SystemExit(f"{path.name}: NaN or inf in mkt/rf before {HOLDOUT_END}")
    full = pd.concat([pd.DataFrame({"mkt": [0.0], "rf": [0.0]}, index=pd.DatetimeIndex([start], name="Date")), df])
    index = (1.0 + full["mkt"]).cumprod()  # 1.0 on the start row
    stock = pd.DataFrame({"price": full["mkt"], "div_yield": 0.0, "total": full["mkt"]}, index=full.index)
    cash = full["rf"].rename("cash")
    return Period("unseen", index.rename(None), stock, cash, end)

# ---------------------------------------------------------------------------
# Rule runs
# ---------------------------------------------------------------------------

def rule_path(period: Period, rule: str, **overrides: float) -> pd.DataFrame:
    p = {**PARAMS, **overrides}
    return reentry_path(period.index, rule, WINDOW, int(p["fast_window"]), float(p["bounce"]), float(p["retrace"]),
                        int(p["lookback"]))


def _sliced_position(period: Period, path: Optional[pd.DataFrame], d0: pd.Timestamp) -> pd.Series:
    if path is None:  # buy-and-hold
        return pd.Series(True, index=period.index.loc[d0:].index)
    p = path["position"].loc[d0:]
    if p.isna().any():
        raise RuntimeError(f"position undefined inside {d0.date()}..{period.end.date()}")
    return p.astype(bool)


def _simulate(period: Period, pos: pd.Series, ord_rate: float, lt_rate: float):
    sl = period.stock.loc[pos.index[0]:]
    return simulate_taxable(sl["price"], sl["div_yield"], period.cash.loc[pos.index[0]:], pos, ord_rate, lt_rate,
                            COST_BPS)


def rule_row(period: Period, name: str, path: Optional[pd.DataFrame], d0: pd.Timestamp,
             tax: Tuple[float, float] = TAX_DECIDING) -> Dict[str, object]:
    pos = _sliced_position(period, path, d0)
    res = _simulate(period, pos, *tax)
    pre = _simulate(period, pos, 0.0, 0.0)
    s, e = pos.index[0], pos.index[-1]
    realized = res.short_term_gains + res.long_term_gains
    if path is None:
        n_prob = n_stop = 0
    else:
        ev = path["event"].loc[d0:].iloc[:-1]  # a decision on the last row fills after the end
        n_prob, n_stop = int((ev == "buy_probation").sum()), int((ev == "stop_out").sum())
    return {
        "rule": name, "start": s.date().isoformat(), "end": e.date().isoformat(),
        "ord_rate": tax[0], "lt_rate": tax[1],
        "cagr_after_sale": cagr(res.final_after_liquidation, s, e),
        "cagr_before_sale": cagr(float(res.equity.iloc[-1]), s, e),
        "cagr_pretax": cagr(pre.final_after_liquidation, s, e),
        "mdd": max_drawdown(res.equity), "mdd_pretax": max_drawdown(pre.equity),
        "switches": res.n_switches, "share_in_stocks": float(pos.mean()),
        "probation_buys": n_prob, "stop_outs": n_stop,
        "short_term_share": res.short_term_gains / realized if realized > 0 else np.nan,
        "tax_paid": res.tax_paid + res.final_tax,
    }


def first_day(paths: Mapping[str, pd.DataFrame]) -> pd.Timestamp:
    firsts = {r: p["position"].first_valid_index() for r, p in paths.items()}
    if len(set(firsts.values())) != 1 or firsts["plain"] is None:
        raise RuntimeError(f"rules do not share one first defined day: {firsts}")
    return firsts["plain"]

# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def _read_json(path: Path) -> Optional[dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, default=_jsonable) + "\n", encoding="utf-8")


def _jsonable(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (pd.Timestamp, date)):
        return x.isoformat()[:10]
    raise TypeError(type(x))


def _deciding(row: Mapping[str, object]) -> Dict[str, object]:
    keys = ("cagr_after_sale", "cagr_before_sale", "cagr_pretax", "mdd", "switches", "share_in_stocks")
    return {k: row[k] for k in keys}

# ---------------------------------------------------------------------------
# Stage 1: selection
# ---------------------------------------------------------------------------

def run_selection(funds_dir: Path, out_dir: Path) -> dict:
    seen, _, _ = load_seen(funds_dir)
    paths = {r: rule_path(seen, r) for r in RULES}
    d0 = first_day(paths)
    rows = [rule_row(seen, r, paths[r], d0) for r in RULES] + [rule_row(seen, "hold", None, d0)]
    df = pd.DataFrame(rows)
    mdd_hold = float(df.loc[df["rule"] == "hold", "mdd"].iloc[0])
    limit = (1.0 - TREND_DD_IMPROVEMENT) * abs(mdd_hold)
    df["eligible"] = ~df["rule"].isin(["plain", "hold"]) & (df["mdd"].abs() <= limit)
    plain = df[df["rule"] == "plain"].iloc[0]

    if _is_default_funds(funds_dir) and TREND_CSV.exists():
        ref = pd.read_csv(TREND_CSV)
        ref = ref[ref["deciding"].astype(str) == "True"].iloc[0]
        if not (abs(plain["cagr_after_sale"] - ref["cagr_trend_after_sale"]) <= 1e-9
                and abs(plain["mdd"] - ref["mdd_trend"]) <= 1e-9 and int(plain["switches"]) == int(ref["switches"])):
            raise SystemExit(f"STOP: plain row does not reproduce {TREND_CSV} deciding row "
                             f"({plain['cagr_after_sale']!r} vs {ref['cagr_trend_after_sale']!r}, "
                             f"{plain['mdd']!r} vs {ref['mdd_trend']!r}, {plain['switches']} vs {ref['switches']})")

    elig = df[df["eligible"]]
    candidate, reason = None, ""
    if elig.empty:
        reason = f"no non-plain rule cut max drawdown by at least {TREND_DD_IMPROVEMENT:.0%} against holding"
    else:
        best = elig.loc[elig["cagr_after_sale"].idxmax()]  # ties: first in RULES order
        if best["cagr_after_sale"] > plain["cagr_after_sale"]:
            candidate = str(best["rule"])
        else:
            reason = (f"best eligible rule ({best['rule']}) does not beat plain after tax "
                      f"({_pct(best['cagr_after_sale'], 2)} vs {_pct(plain['cagr_after_sale'], 2)})")
    verdict = f"CANDIDATE: {candidate}" if candidate else "PARK (no candidate)"

    opened = _read_json(Path(out_dir) / "holdout_opened.json")
    if opened is not None and opened.get("candidate") != candidate:
        raise Refused(f"holdout already opened for {opened.get('candidate')!r}; this selection gives {candidate!r}. "
                      f"Not overwriting selection.json.")

    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "selection.csv", index=False)
    _write_json(out_dir / "selection.json", {
        "candidate": candidate, "verdict": verdict, "reason": reason, "run_date": date.today().isoformat(),
        "d0": d0, "end": seen.end, "tax": list(TAX_DECIDING), "mdd_hold": mdd_hold, "mdd_limit": -limit,
        "rules": {r["rule"]: {**_deciding(r), "eligible": bool(e)} for r, e in zip(rows, df["eligible"])},
    })
    write_summary(out_dir)
    print(_fmt_rule_table(df).to_string(index=False))
    print(f"\nSelection: {verdict}" + (f" ({reason})" if reason else ""))
    return {"candidate": candidate, "verdict": verdict}

# ---------------------------------------------------------------------------
# Stage 2: unseen test
# ---------------------------------------------------------------------------

def _criteria(c: Mapping, p: Mapping, h: Mapping) -> List[Dict[str, object]]:
    limit_hold = (1.0 - TREND_DD_IMPROVEMENT) * abs(h["mdd"])
    return [
        {"criterion": "after-tax return at least 0.3 points above plain",
         "value": c["cagr_after_sale"], "threshold": p["cagr_after_sale"] + MIN_RETURN_EDGE,
         "met": bool(c["cagr_after_sale"] >= p["cagr_after_sale"] + MIN_RETURN_EDGE)},
        {"criterion": "max drawdown no more than 5 points deeper than plain",
         "value": c["mdd"], "threshold": -(abs(p["mdd"]) + MAX_EXTRA_DRAWDOWN),
         "met": bool(abs(c["mdd"]) <= abs(p["mdd"]) + MAX_EXTRA_DRAWDOWN)},
        {"criterion": "max drawdown at least 25% smaller than holding",
         "value": c["mdd"], "threshold": -limit_hold, "met": bool(abs(c["mdd"]) <= limit_hold)},
    ]


def run_holdout(funds_dir: Path, out_dir: Path) -> dict:
    sel = _read_json(out_dir / "selection.json")
    if sel is None:
        raise Refused(f"{out_dir / 'selection.json'} is missing: run the selection stage first (no flag)")
    cand = sel.get("candidate")
    if cand is None:
        raise Refused("selection found no candidate (PARK): the unseen data stays unopened")
    if cand not in RULES or cand == "plain":
        raise Refused(f"selection.json names an invalid candidate {cand!r}")
    prev = _read_json(out_dir / "holdout_opened.json")
    if prev is not None and prev.get("candidate") != cand:
        raise Refused(f"the unseen test was already opened on {prev.get('opened')} for {prev.get('candidate')!r}; "
                      f"refusing to open it again for {cand!r}")
    unseen = load_unseen(funds_dir)  # refuses if french_daily.parquet is missing

    # Only the candidate and plain are run on the unseen data (plus holding).
    paths = {"plain": rule_path(unseen, "plain"), cand: rule_path(unseen, cand)}
    d0 = first_day(paths)
    rows = [rule_row(unseen, cand, paths[cand], d0), rule_row(unseen, "plain", paths["plain"], d0),
            rule_row(unseen, "hold", None, d0)]
    df = pd.DataFrame(rows)
    crit = _criteria(rows[0], rows[1], rows[2])
    verdict = "PASS" if all(c["met"] for c in crit) else "FAIL — parked"
    df.to_csv(out_dir / "holdout.csv", index=False)
    _write_json(out_dir / "holdout_opened.json", {
        "candidate": cand, "opened": prev["opened"] if prev else date.today().isoformat(),
        "last_run": date.today().isoformat(), "verdict": verdict, "d0": d0, "end": unseen.end,
        "criteria": crit,
    })
    write_summary(out_dir)
    print(_fmt_rule_table(df).to_string(index=False))
    for c in crit:
        print(f"- {c['criterion']}: {_pct(c['value'], 2)} vs {_pct(c['threshold'], 2)} -> {'met' if c['met'] else 'NOT met'}")
    print(f"\nUnseen test ({cand}): {verdict}")
    return {"candidate": cand, "verdict": verdict}

# ---------------------------------------------------------------------------
# Stage 3: detail
# ---------------------------------------------------------------------------

def strategy_returns(stock_ret: pd.Series, cash: pd.Series, pos: pd.Series, cost_bps: float = COST_BPS) -> pd.Series:
    """Pre-tax daily return on rows 1.. of `pos`: stock return if pos[t-1] else cash return, with the
    switching cost deducted on the day the position changes. Compounds to simulate_taxable at 0/0."""
    p = pos.to_numpy(dtype=bool)
    sr = stock_ret.reindex(pos.index).to_numpy(dtype=np.float64)
    cr = cash.reindex(pos.index).to_numpy(dtype=np.float64)
    r = np.where(p[:-1], sr[1:], cr[1:])
    r = (1.0 + r) * np.where(p[1:] != p[:-1], 1.0 - cost_bps / 1e4, 1.0) - 1.0
    return pd.Series(r, index=pos.index[1:])


def block_bootstrap_cagr_diff(a: pd.Series, b: pd.Series, start: pd.Timestamp, block: int = BOOT_BLOCK,
                              n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> Tuple[float, float, float]:
    """(point, 2.5%, 97.5%) of compound yearly return a minus b, paired moving-block bootstrap on daily
    returns (same drawn rows for both; pattern of src.vol_sizing.block_bootstrap_sharpe_diff)."""
    if not a.index.equals(b.index):
        raise ValueError("paired series must share one index")
    years = (a.index[-1] - pd.Timestamp(start)).days / 365.25
    la, lb = np.log1p(a.to_numpy()), np.log1p(b.to_numpy())

    def diff(pa: np.ndarray, pb: np.ndarray) -> float:
        return float(np.exp(pa.sum() / years) - np.exp(pb.sum() / years))

    T = len(la)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(T / block))
    samples = np.empty(n_boot)
    for k in range(n_boot):
        starts = rng.integers(0, T - block + 1, size=n_blocks)
        pos = (starts[:, None] + np.arange(block)[None, :]).ravel()[:T]
        samples[k] = diff(la[pos], lb[pos])
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return diff(la, lb), float(lo), float(hi)


def _fills(path: pd.DataFrame, kinds: Sequence[str]) -> List[pd.Timestamp]:
    """Fill dates (decision row + 1) of the given events."""
    idx = path.index
    rows = np.flatnonzero(path["event"].isin(kinds).to_numpy())
    return [idx[r + 1] for r in rows if r + 1 < len(idx)]


def spells(period: Period, plain: pd.DataFrame, cand: pd.DataFrame, cand_name: str, d0: pd.Timestamp) -> pd.DataFrame:
    lvl = period.index
    pos_p = plain["position"].loc[d0:].astype(bool)
    pos_c = cand["position"].loc[d0:].astype(bool)
    dates = pos_p.index
    out_ = ~pos_p.to_numpy()
    cand_buys = _fills(cand, ("buy", "buy_probation"))
    cand_stops = _fills(cand, ("stop_out",))
    cand_sells = _fills(cand, ("sell",))  # normal month-end sells (after probation ended)
    rows = []
    i = 0
    while i < len(out_):
        if not out_[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(out_) and out_[j + 1]:
            j += 1
        a = dates[i]
        b = dates[j + 1] if j + 1 < len(dates) else None  # plain's buy-back fill
        last = b if b is not None else dates[-1]
        dec_row = lvl.index.get_loc(a) - 1                # the sale-decision row
        pre_high = float(plain["pre_high"].iloc[dec_row])
        window = lvl.loc[a:last]
        low_date = window.idxmin()
        cb = [d for d in cand_buys if a <= d <= last]
        n_stop = sum(1 for d in cand_stops if a <= d <= last)
        n_sell = sum(1 for d in cand_sells if a < d <= last)  # a sale filled on `a` is the spell's own sale
        c_in_end = bool(pos_c.loc[last])
        final = cb[-1] if (cb and c_in_end) else None
        p_lvl = float(lvl.loc[b]) if b is not None else np.nan
        f_lvl = float(lvl.loc[final]) if final is not None else np.nan
        rows.append({
            "period": period.name, "candidate": cand_name,
            "kind": "start (out on the first day)" if i == 0 else "sale",
            "sale_fill": a.date().isoformat(), "sale_level": float(lvl.loc[a]),
            "pre_high": pre_high, "low_date": low_date.date().isoformat(), "low": float(window.min()),
            "fall_from_pre_high": float(window.min()) / pre_high - 1.0,
            "plain_buy_fill": b.date().isoformat() if b is not None else "", "plain_buy_level": p_lvl,
            "candidate_in_at_sale": bool(pos_c.loc[a]),
            "cand_first_buy_fill": cb[0].date().isoformat() if cb else "",
            "cand_first_buy_level": float(lvl.loc[cb[0]]) if cb else np.nan,
            "cand_stop_outs": n_stop, "cand_month_end_sells": n_sell,
            "cand_final_buy_fill": final.date().isoformat() if final is not None else "",
            "cand_final_buy_level": f_lvl,
            "cand_below_plain_pct": 1.0 - f_lvl / p_lvl if np.isfinite(f_lvl) and np.isfinite(p_lvl) else np.nan,
        })
        i = j + 1
    return pd.DataFrame(rows)


def decades(period: Period, curves: Mapping[str, pd.Series]) -> pd.DataFrame:
    """Per calendar decade, slices of the full-period pre-tax equity curves (not restarted): the base is
    the last close before the decade (the start close for the first one); drawdown peak inside the slice."""
    any_eq = next(iter(curves.values()))
    dec = (any_eq.index.year // 10) * 10
    rows = []
    for d in sorted(set(dec[1:])):  # row 0 is the start close, not a return day
        row: Dict[str, object] = {"period": period.name, "decade": f"{d}s"}
        for name, eq in curves.items():
            inside = eq.index[(eq.index.year // 10) * 10 == d]
            before = eq.index[eq.index < inside[0]]
            seg = eq.loc[(before[-1] if len(before) else inside[0]):inside[-1]]
            row["from"], row["to"] = seg.index[0].date().isoformat(), seg.index[-1].date().isoformat()
            row[f"cagr_{name}"] = cagr(float(seg.iloc[-1]), seg.index[0], seg.index[-1], float(seg.iloc[0]))
            row[f"mdd_{name}"] = max_drawdown(seg)
        rows.append(row)
    return pd.DataFrame(rows)


def sensitivity(period: Period, cand: str, d0: pd.Timestamp, taxes: Sequence[Tuple[float, float]]) -> pd.DataFrame:
    plain = rule_path(period, "plain")
    variants: List[Tuple[str, Dict[str, float], bool]] = []
    key = PARAM_OF_RULE.get(cand)
    variants.append((f"{key}={PARAMS[key]:g}" if key else "-", {}, True))
    if NEIGHBOURS.get(cand):
        k, vals = NEIGHBOURS[cand]
        variants += [(f"{k}={v:g}", {k: v}, False) for v in vals]
    vpaths = {label: rule_path(period, cand, **ov) for label, ov, _ in variants}
    if any(p["position"].first_valid_index() != d0 for p in vpaths.values()):
        raise RuntimeError("a parameter variant changes the first defined day")
    rows = []
    for o, lt in taxes:
        pr = rule_row(period, "plain", plain, d0, (o, lt))
        for label, ov, chosen in variants:
            cr = rule_row(period, cand, vpaths[label], d0, (o, lt))
            diff = cr["cagr_after_sale"] - pr["cagr_after_sale"]
            rows.append({
                "period": period.name, "candidate": cand, "parameter": label, "chosen": chosen,
                "tax": "pre-tax" if (o, lt) == (0.0, 0.0) else f"{o * 100:g}/{lt * 100:g}",
                "cagr_cand": cr["cagr_after_sale"], "cagr_plain": pr["cagr_after_sale"], "diff_vs_plain": diff,
                "mdd_cand": cr["mdd"], "mdd_plain": pr["mdd"], "switches_cand": cr["switches"],
                "fragile": bool(diff <= 0.0),
            })
    return pd.DataFrame(rows)


def _pretax_curve(period: Period, pos: pd.Series) -> pd.Series:
    return _simulate(period, pos, 0.0, 0.0).equity


def run_detail(funds_dir: Path, out_dir: Path) -> None:
    opened = _read_json(out_dir / "holdout_opened.json")
    if opened is None or opened.get("verdict") != "PASS":
        raise Refused("the detail stage runs only after a recorded PASS of the unseen test "
                      f"({'not opened' if opened is None else opened.get('verdict')})")
    sel = _read_json(out_dir / "selection.json")
    cand = opened["candidate"]
    if sel is None or sel.get("candidate") != cand:
        raise Refused("selection.json does not match the opened candidate")
    seen, assets, irx = load_seen(funds_dir)
    unseen = load_unseen(funds_dir)

    sp, dc, sens, boot = [], [], [], []
    for period, taxes in ((seen, [TAX_DECIDING] + list(TAX_SENSITIVITY)), (unseen, [TAX_DECIDING, (0.0, 0.0)])):
        paths = {"plain": rule_path(period, "plain"), cand: rule_path(period, cand)}
        d0 = first_day(paths)
        pos = {k: _sliced_position(period, p, d0) for k, p in paths.items()}
        pos["hold"] = _sliced_position(period, None, d0)
        sp.append(spells(period, paths["plain"], paths[cand], cand, d0))
        curves = {"cand": _pretax_curve(period, pos[cand]), "plain": _pretax_curve(period, pos["plain"]),
                  "hold": _pretax_curve(period, pos["hold"])}
        dc.append(decades(period, curves))
        sens.append(sensitivity(period, cand, d0, taxes))
        stock = period.stock["price"] + period.stock["div_yield"]  # what simulate_taxable earns at 0/0
        rc = strategy_returns(stock, period.cash, pos[cand])
        rp = strategy_returns(stock, period.cash, pos["plain"])
        point, lo, hi = block_bootstrap_cagr_diff(rc, rp, d0, BOOT_BLOCK, N_BOOT, BOOT_SEED)
        boot.append({"period": period.name, "candidate": cand, "start": d0.date().isoformat(),
                     "end": period.end.date().isoformat(), "n_days": len(rc), "diff_pretax_cagr": point,
                     "lo_95": lo, "hi_95": hi, "block": BOOT_BLOCK, "n_boot": N_BOOT, "seed": BOOT_SEED})
        if period.name == "seen":
            mix = mixes(period, assets, irx, pos[cand], pos["plain"], d0)

    pd.concat(sp, ignore_index=True).to_csv(out_dir / "detail_spells.csv", index=False)
    pd.concat(dc, ignore_index=True).to_csv(out_dir / "detail_decades.csv", index=False)
    pd.concat(sens, ignore_index=True).to_csv(out_dir / "detail_sensitivity.csv", index=False)
    pd.DataFrame(boot).to_csv(out_dir / "detail_bootstrap.csv", index=False)
    mix.to_csv(out_dir / "detail_mix.csv", index=False)
    write_summary(out_dir)
    print(f"Detail written to {out_dir}")


def mixes(seen: Period, assets, irx: pd.Series, pos_c: pd.Series, pos_p: pd.Series, d0: pd.Timestamp) -> pd.DataFrame:
    """Pre-tax, seen period only. 60/40 with yearly December rebalance; the stock sleeve's daily return is
    the strategy's pre-tax return on the stock total return (as in fund_backtests.run_mixes)."""
    total = seen.stock["total"]
    cols = {"stocks": total.loc[d0:].iloc[1:], "cand": strategy_returns(total, seen.cash, pos_c),
            "plain_trend": strategy_returns(total, seen.cash, pos_p),
            "bonds": assets["bonds"].returns["total"]}
    rets, _ = aligned(cols, d0, seen.end)
    cash = cash_returns(irx, calendar_with_start(rets, d0))
    s, b = MIX
    ports = [
        (f"{s * 100:.0f}/{b * 100:.0f} held", {"stocks": s, "bonds": b}),
        (f"{s * 100:.0f}/{b * 100:.0f}, plain trend rule on stocks", {"plain_trend": s, "bonds": b}),
        (f"{s * 100:.0f}/{b * 100:.0f}, candidate on stocks", {"cand": s, "bonds": b}),
        ("100% stocks, candidate", {"cand": 1.0}),
        ("100% stocks held", {"stocks": 1.0}),
    ]
    rows = []
    for label, w in ports:
        m = metrics(simulate_mix(rets, w, COST_BPS, start=d0), cash)
        rows.append({"portfolio": label, "start": d0.date().isoformat(), "end": seen.end.date().isoformat(),
                     "cagr": m["cagr"], "vol": m["vol"], "sharpe": m["sharpe"], "max_drawdown": m["max_drawdown"]})
    return pd.DataFrame(rows)

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _fmt_rule_table(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "rule": df["rule"],
        "after tax, after final sale": df["cagr_after_sale"].map(lambda x: _pct(x, 2)),
        "after tax, before final sale": df["cagr_before_sale"].map(lambda x: _pct(x, 2)),
        "pre-tax": df["cagr_pretax"].map(lambda x: _pct(x, 2)),
        "max drawdown (after tax)": df["mdd"].map(_pct),
        "max drawdown (pre-tax)": df["mdd_pretax"].map(_pct),
        "switches": df["switches"], "time in stocks": df["share_in_stocks"].map(_pct),
        "probation buys": df["probation_buys"], "stop-outs": df["stop_outs"],
        "short-term share of gains": df["short_term_share"].map(_pct),
        "tax paid": df["tax_paid"].map(lambda x: f"{x:.3f}"),
    })
    if "eligible" in df.columns:
        out["eligible"] = [("-" if r in ("plain", "hold") else ("yes" if e else "no"))
                           for r, e in zip(df["rule"], df["eligible"])]
    return out


def _rules_section() -> List[str]:
    lim = 1.0 - TREND_DD_IMPROVEMENT
    return [
        "## Rules set before the run", "",
        f"Selling is the same for every rule: on each month's last trading day, if the US total-return index "
        f"closes at or below its {WINDOW}-day average, sell at the next day's close and hold T-bills. "
        f"While out, the buy-back test is checked every day and fills at the next day's close. "
        f"All windows count trading rows.", "",
        *[f"- `{r}`: buy back on {t}." for r, t in RULE_TEXT.items()],
        "- Backstop: every rule other than `plain` also buys back whenever `plain`'s condition holds (a month-end "
        f"close above the {WINDOW}-day average).", "",
        f"Probation: a buy-back by `ma50`, `bounce10` or `halfway` while the close is still at or below the "
        f"{WINDOW}-day average is on probation. During probation the month-end sell check is paused; a close below "
        f"the lowest close since the original sale sells at the next day's close (stop-out) and the rule is out "
        f"again, tracking the low from that close; probation ends at the first month-end close above the "
        f"{WINDOW}-day average, after which the normal sell rule applies. `daily200` has no probation.", "",
        f"Costs {COST_BPS:g} bp per switch. Tax: dividends at the long-term rate, T-bill interest at the ordinary "
        f"rate, sales by holding period (> 365 days long-term), losses carried forward; deciding rates "
        f"{TAX_DECIDING[0]:.0%} ordinary / {TAX_DECIDING[1]:.0%} long-term. No parameter is tuned.", "",
        f"Selection (seen data, 1993 onward): the candidate is the non-plain rule with the highest after-tax "
        f"yearly return after the final sale among those whose max drawdown is at least "
        f"{TREND_DD_IMPROVEMENT:.0%} smaller than holding's. If none qualifies, or the best does not beat "
        f"`plain` after tax, the rule is parked and the unseen data stays unopened.", "",
        f"Unseen test (1926-07 to {HOLDOUT_END}, run once, candidate only, against `plain` and holding). "
        f"PASS needs all three:",
        f"1. after-tax yearly return (after the final sale) at least {MIN_RETURN_EDGE * 100:.1f} points above `plain`;",
        f"2. max drawdown no more than {MAX_EXTRA_DRAWDOWN * 100:.0f} points deeper than `plain`'s;",
        f"3. max drawdown at least {TREND_DD_IMPROVEMENT:.0%} smaller than holding's "
        f"(|drawdown| <= {lim:.2f} x holding's).",
        "Otherwise FAIL: the rule is parked and the detail stage does not run.", "",
    ]


def _crit_lines(crit: Sequence[Mapping]) -> List[str]:
    return [f"- {c['criterion']}: {_pct(c['value'], 2)} against a limit of {_pct(c['threshold'], 2)}: "
            f"**{'met' if c['met'] else 'not met'}**." for c in crit]


def _fmt_spells(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "sale fill": df["sale_fill"] + np.where(df["kind"] == "sale", "", " (start)"),
        "level": df["sale_level"].map(lambda x: f"{x:.3f}"),
        "low (date)": [f"{x:.3f} ({d})" for x, d in zip(df["low"], df["low_date"])],
        "fall from pre-sale high": df["fall_from_pre_high"].map(_pct),
        "plain buy-back": [f"{d} @ {x:.3f}" if d else "still out" for d, x in
                           zip(df["plain_buy_fill"].fillna(""), df["plain_buy_level"])],
        "candidate first buy": [f"{d} @ {x:.3f}" if d else "-" for d, x in
                                zip(df["cand_first_buy_fill"].fillna(""), df["cand_first_buy_level"])],
        "candidate stop-outs / month-end sells": [f"{a} / {b}" for a, b in
                                                  zip(df["cand_stop_outs"], df["cand_month_end_sells"])],
        "candidate final buy": [f"{d} @ {x:.3f}" if d else ("held through" if held else "-") for d, x, held in
                                zip(df["cand_final_buy_fill"].fillna(""), df["cand_final_buy_level"],
                                    df["candidate_in_at_sale"])],
        "candidate below plain": df["cand_below_plain_pct"].map(_pct),
    })


def _detail_section(out_dir: Path) -> List[str]:
    files = {k: out_dir / f"detail_{k}.csv" for k in ("spells", "decades", "sensitivity", "bootstrap", "mix")}
    if not all(f.exists() for f in files.values()):
        return []
    sp, dc, se, bo, mx = (pd.read_csv(files[k], keep_default_na=True) for k in
                          ("spells", "decades", "sensitivity", "bootstrap", "mix"))
    lines = ["## Detail (reported; decides nothing)", ""]
    lines += [f"### Out-spells of `plain` with a fall of at least {SPELL_FALL_SHOWN:.0%} from the pre-sale high", "",
              "Levels are the total-return index (1.0 on each period's start row). 'Candidate below plain' is how far "
              "below (+) or above (-) plain's buy-back level the candidate's last buy-back of the spell was. "
              "All spells are in detail_spells.csv.", ""]
    for name in ("seen", "unseen"):
        s = sp[(sp["period"] == name) & (sp["fall_from_pre_high"] <= -SPELL_FALL_SHOWN)]
        lines += [f"**{name}**", "", _md(_fmt_spells(s)) if len(s) else "(none)", ""]
    lines += ["### By decade (pre-tax, slices of the full-period runs)", ""]
    dfmt = pd.DataFrame({"period": dc["period"], "decade": dc["decade"],
                         "span": [f"{a}..{b}" for a, b in zip(dc["from"], dc["to"])]})
    for k in ("cand", "plain", "hold"):
        dfmt[f"return {k}"] = dc[f"cagr_{k}"].map(lambda x: _pct(x, 2))
    for k in ("cand", "plain", "hold"):
        dfmt[f"max dd {k}"] = dc[f"mdd_{k}"].map(_pct)
    lines += [_md(dfmt), ""]
    lines += ["### Sensitivity: neighbouring parameters and tax rates", "",
              "Return is after the final sale (pre-tax where marked). Fragile = the candidate no longer beats `plain`.",
              ""]
    lines += [_md(pd.DataFrame({
        "period": se["period"], "parameter": se["parameter"] + np.where(se["chosen"], " (chosen)", ""),
        "tax": se["tax"], "candidate": se["cagr_cand"].map(lambda x: _pct(x, 2)),
        "plain": se["cagr_plain"].map(lambda x: _pct(x, 2)),
        "difference": se["diff_vs_plain"].map(lambda x: f"{x * 100:+.2f} pts"),
        "max dd candidate / plain": [f"{_pct(a)} / {_pct(b)}" for a, b in zip(se["mdd_cand"], se["mdd_plain"])],
        "fragile": se["fragile"].map({True: "FRAGILE", False: "no"}),
    })), ""]
    lines += ["### Uncertainty: pre-tax yearly return, candidate minus plain", "",
              f"95% moving-block bootstrap on paired daily strategy returns ({BOOT_BLOCK}-row blocks, {N_BOOT} "
              f"replicates, seed {BOOT_SEED}, the same rows drawn for both).", ""]
    lines += [_md(pd.DataFrame({
        "period": bo["period"], "span": [f"{a}..{b}" for a, b in zip(bo["start"], bo["end"])],
        "difference": bo["diff_pretax_cagr"].map(lambda x: f"{x * 100:+.2f} pts"),
        "95% interval": [f"[{a * 100:+.2f}, {b * 100:+.2f}] pts" for a, b in zip(bo["lo_95"], bo["hi_95"])],
    })), ""]
    lines += [f"### On the {MIX[0] * 100:.0f}/{MIX[1] * 100:.0f} mix (seen period, pre-tax)", "",
              "Yearly December rebalance; the stock sleeve follows the rule, the bond sleeve is spliced BND/VBMFX.", ""]
    lines += [_md(pd.DataFrame({
        "portfolio": mx["portfolio"], "yearly return": mx["cagr"].map(lambda x: _pct(x, 2)),
        "volatility": mx["vol"].map(_pct), "Sharpe": mx["sharpe"].map(lambda x: f"{x:.3f}"),
        "max drawdown": mx["max_drawdown"].map(_pct),
    })), ""]
    lines += ["Time in the market, switches, short-term share of gains and total tax are in the selection and "
              "unseen-test tables above.", "",
              "### Still untested", "",
              "- Foreign markets (Japan, Canada, UK, Germany): kept unopened for the later design-and-mix step.",
              f"- Windows count rows. Saturdays traded until 1952-05-24, so {WINDOW} rows was about 8 months before "
              f"mid-1952 against about 9.5 after.",
              "- The unseen test has no dividend/price split: all return is treated as price gain, so holding defers "
              "all tax to the final sale there.",
              "- The unseen T-bill series is rounded to 0.01% a day and is 0 from 1932-04 to 1950-08.",
              "- The fast rules also buy on the `plain` condition as a backstop.", ""]
    return lines


def write_summary(out_dir: Path) -> None:
    out_dir = Path(out_dir)
    lines = ["# Buy-back rule test for the 200-day trend rule", "",
             f"Report rebuilt {date.today().isoformat()} from the stages that have run. "
             f"Plan: `.claude/plans/reentry-rule-test.md`.", ""]
    lines += _rules_section()
    sel = _read_json(out_dir / "selection.json")
    if sel is not None and (out_dir / "selection.csv").exists():
        df = pd.read_csv(out_dir / "selection.csv")
        lines += ["## Stage 1: selection on seen data", "",
                  f"Run {sel['run_date']}. US stocks (spliced VTSMX/VTI total return), {sel['d0']}..{sel['end']}; "
                  f"every rule and holding start on {sel['d0']}, the first day the `plain` position is defined. "
                  f"After tax at {TAX_DECIDING[0]:.0%}/{TAX_DECIDING[1]:.0%}; tax paid in units of the start value. "
                  f"Eligible = max drawdown within {_pct(abs(sel['mdd_limit']))} "
                  f"({1 - TREND_DD_IMPROVEMENT:.2f} x holding's {_pct(abs(sel['mdd_hold']))}).", "",
                  _md(_fmt_rule_table(df)), "",
                  f"**Selection: {sel['verdict']}**" + (f" ({sel['reason']})" if sel.get("reason") else ""), ""]
    opened = _read_json(out_dir / "holdout_opened.json")
    if opened is not None and (out_dir / "holdout.csv").exists():
        df = pd.read_csv(out_dir / "holdout.csv")
        lines += ["## Stage 2: unseen test", "",
                  f"Opened {opened['opened']} (last run {opened['last_run']}) for `{opened['candidate']}` only. "
                  f"Ken French daily market total return and T-bill rate, {opened['d0']}..{opened['end']} "
                  f"(start row {FRENCH_START_ROW} at 1.0). All return is treated as price gain (no dividend split), "
                  f"taxed at {TAX_DECIDING[0]:.0%}/{TAX_DECIDING[1]:.0%}; pre-tax figures beside.", "",
                  _md(_fmt_rule_table(df)), ""]
        lines += _crit_lines(opened["criteria"]) + ["", f"**Verdict: {opened['verdict']}**", ""]
    lines += _detail_section(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--open-holdout", action="store_true", help="run the unseen test once (candidate only)")
    mode.add_argument("--detail", action="store_true", help="detail stage; only after a recorded PASS")
    ap.add_argument("--funds-dir", type=Path, default=FUNDS_DIR, help="fund parquet directory (default data/funds)")
    ap.add_argument("--out-dir", type=Path, default=OUT, help="output directory (default data/audit/reentry)")
    args = ap.parse_args(argv)
    pd.set_option("display.width", 240)
    if args.open_holdout:
        run_holdout(args.funds_dir, args.out_dir)
    elif args.detail:
        run_detail(args.funds_dir, args.out_dir)
    else:
        run_selection(args.funds_dir, args.out_dir)


if __name__ == "__main__":
    main()
