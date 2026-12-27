#!/usr/bin/env python3
"""Three fund backtests with pass rules fixed before the run (.claude/plans/fund-backtests.md).

0. Splice check: ETF vs older fund over their overlap; stop if monthly correlation < 0.98 or the
   yearly-return gap > 0.3 points.
1. US stock / US bond mixes, yearly December rebalance (no pass rule; marks the most stock-heavy
   mix whose max drawdown stayed within 35%).
2. International 0-40% of stocks. Pass: the 20% blend beats 100% US on Sharpe (monthly, over
   T-bills) in at least two-thirds of rolling 10-year windows.
3. 200-day trend rule, month-end check, taxed at 24% ordinary / 15% long-term. Pass: max drawdown
   at least 25% smaller than buy-and-hold AND after-tax yearly return within 1 point.

Reads data/funds/ (written by scripts/fetch_funds.py); writes data/audit/fund_backtests/.

Usage:
    .venv/Scripts/python scripts/fund_backtests.py
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Dict, List, Mapping, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fund_backtest import (  # noqa: E402
    FUNDS_DIR, cagr, cash_returns, episode_drawdown, fund_path, last_complete_month_end, load_fund, max_drawdown,
    metrics, monthly_cash, overlap_stats, rolling_window_sharpes, sharpe_monthly, simulate_mix, simulate_taxable,
    splice, to_monthly, trend_positions,
)
from src.vol_sizing import block_bootstrap_sharpe_diff  # noqa: E402

OUT = ROOT / "data" / "audit" / "fund_backtests"

PAIRS: Dict[str, Tuple[str, str]] = {"us": ("VTI", "VTSMX"), "intl": ("VXUS", "VGTSX"), "bonds": ("BND", "VBMFX")}
IRX = "^IRX"

MIN_CORR = 0.98
MAX_GAP_POINTS = 0.3

MIXES = [(1.0, 0.0), (0.9, 0.1), (0.8, 0.2), (0.7, 0.3), (0.6, 0.4), (0.5, 0.5), (0.4, 0.6)]  # (stocks, bonds)
DIST_TAX = {"us": 0.15, "bonds": 0.24}  # Test 1 tax on distributions only
DD_TOLERANCE = 0.35
EPISODES = {
    "2000-02": ("2000-03-01", "2002-12-31"),
    "2007-09": ("2007-10-01", "2009-03-31"),
    "2020": ("2020-02-01", "2020-04-30"),
    "2022": ("2022-01-01", "2022-12-31"),
}

INTL_WEIGHTS = [0.0, 0.1, 0.2, 0.3, 0.4]
INTL_DECIDING = 0.2
INTL_PASS_FRACTION = 2 / 3
WINDOW_YEARS = 10

TAX_DECIDING = (0.24, 0.15)  # (ordinary, long-term); Florida: no state tax
TAX_SENSITIVITY = [(0.22, 0.15), (0.32, 0.15), (0.35, 0.188)]
TREND_WINDOW = 200
TREND_DD_IMPROVEMENT = 0.25
TREND_RETURN_SLACK = 0.01

COST_BPS = 2.0
BOOT_BLOCK = 6
N_BOOT = 2000
BOOT_SEED = 0


@dataclass
class Asset:
    name: str
    etf: str
    fund: str
    returns: pd.DataFrame       # total / price / div_yield, spliced
    first_date: pd.Timestamp    # older fund's first close (level before the first return)
    splice_date: pd.Timestamp


def _pct(x: float, d: int = 1) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x * 100:.{d}f}%"


def _md(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out)

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_all() -> Tuple[Dict[str, pd.DataFrame], pd.Series]:
    syms = [s for pair in PAIRS.values() for s in pair] + [IRX]
    missing = [fund_path(s, FUNDS_DIR).name for s in syms if not fund_path(s, FUNDS_DIR).exists()]
    if not FUNDS_DIR.is_dir() or missing:
        what = f"{FUNDS_DIR} is missing" if not FUNDS_DIR.is_dir() else f"missing in {FUNDS_DIR}: {', '.join(missing)}"
        raise SystemExit(f"{what}: run scripts/fetch_funds.py first")
    raw = {s: load_fund(s, FUNDS_DIR) for s in syms if s != IRX}
    irx = load_fund(IRX, FUNDS_DIR)["Close"]
    return raw, irx


def data_end(raw: Mapping[str, pd.DataFrame]) -> pd.Timestamp:
    """Last complete month end on the calendar shared by all six funds."""
    common_last = min(df.index[-1] for df in raw.values())
    cal = raw["VTI"].index[raw["VTI"].index <= common_last]
    return last_complete_month_end(cal)


def splice_check(raw: Mapping[str, pd.DataFrame], end: pd.Timestamp) -> Tuple[Dict[str, Asset], pd.DataFrame]:
    assets, rows = {}, []
    for name, (etf, fund) in PAIRS.items():
        st = overlap_stats(raw[etf], raw[fund], end=end)
        sp = splice(raw[etf], raw[fund])
        assets[name] = Asset(name, etf, fund, sp.loc[:end], sp.attrs["first_date"], sp.attrs["splice_date"])
        ok = st["monthly_corr"] >= MIN_CORR and st["gap_points"] <= MAX_GAP_POINTS
        rows.append({"asset": name, "etf": etf, "fund": fund, "fund_from": raw[fund].index[0].date(),
                     "etf_from (splice)": sp.attrs["splice_date"].date(),
                     "overlap": f"{st['start'].date()}..{st['end'].date()}", "days": st["n_days"],
                     "monthly_corr": f"{st['monthly_corr']:.4f}", "cagr_etf": _pct(st["cagr_etf"], 2),
                     "cagr_fund": _pct(st["cagr_fund"], 2), "gap_points": f"{st['gap_points']:.3f}",
                     "ok": "yes" if ok else "NO"})
    return assets, pd.DataFrame(rows)


def aligned(cols: Mapping[str, pd.Series], start: pd.Timestamp, end: pd.Timestamp) -> Tuple[pd.DataFrame, int]:
    """Returns after `start` up to `end` on the union calendar; a day missing for one asset is a
    zero return there (its next return spans both days). Returns the frame and the fill count."""
    df = pd.concat(cols, axis=1)
    df = df.loc[(df.index > start) & (df.index <= end)]
    filled = int(df.isna().sum().sum())
    return df.fillna(0.0), filled


def calendar_with_start(rets: pd.DataFrame, start: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([start]).append(pd.DatetimeIndex(rets.index))

# ---------------------------------------------------------------------------
# Test 1: stock / bond mixes
# ---------------------------------------------------------------------------

def run_mixes(assets: Dict[str, Asset], irx: pd.Series, end: pd.Timestamp) -> Tuple[pd.DataFrame, Dict]:
    us, bonds = assets["us"], assets["bonds"]
    start = max(us.first_date, bonds.first_date)
    total, filled = aligned({"us": us.returns["total"], "bonds": bonds.returns["total"]}, start, end)
    after_tax = {k: a.returns["price"] + a.returns["div_yield"] * (1.0 - DIST_TAX[k]) for k, a in
                 (("us", us), ("bonds", bonds))}
    taxed, _ = aligned(after_tax, start, end)
    cash = cash_returns(irx, calendar_with_start(total, start))
    rows = []
    for s, b in MIXES:
        w = {"us": s, "bonds": b}
        eq = simulate_mix(total, w, COST_BPS, start=start)
        eq_tax = simulate_mix(taxed, w, COST_BPS, start=start)
        m = metrics(eq, cash)
        row = {"stocks": s, "bonds": b, "cagr": m["cagr"],
               "cagr_after_dist_tax": cagr(float(eq_tax.iloc[-1]), start, eq_tax.index[-1]),
               "vol": m["vol"], "sharpe": m["sharpe"], "max_drawdown": m["max_drawdown"],
               "longest_underwater_days": m["longest_underwater_days"],
               "worst_calendar_year": m["worst_calendar_year"], "worst_year": m["worst_year"],
               "worst_12m": m["worst_12m"]}
        for label, (a, z) in EPISODES.items():
            row[f"dd_{label}"] = episode_drawdown(eq, a, z)
        rows.append(row)
    df = pd.DataFrame(rows)
    within = df[df["max_drawdown"].abs() <= DD_TOLERANCE]
    marked = within.sort_values("stocks", ascending=False).iloc[0] if len(within) else None
    df["marked_within_35pct"] = False
    if marked is not None:
        df.loc[marked.name, "marked_within_35pct"] = True
    info = {"start": start, "end": end, "filled": filled,
            "marked": None if marked is None else (marked["stocks"], marked["bonds"])}
    return df, info

# ---------------------------------------------------------------------------
# Test 2: international
# ---------------------------------------------------------------------------

def run_international(assets: Dict[str, Asset], irx: pd.Series, end: pd.Timestamp):
    us, intl = assets["us"], assets["intl"]
    start = max(us.first_date, intl.first_date)
    rets, filled = aligned({"us": us.returns["total"], "intl": intl.returns["total"]}, start, end)
    cash = cash_returns(irx, calendar_with_start(rets, start))
    eqs = {w: simulate_mix(rets, {"us": 1.0 - w, "intl": w}, COST_BPS, start=start) for w in INTL_WEIGHTS}
    monthly = {w: to_monthly(e) for w, e in eqs.items()}
    cash_m = monthly_cash(cash, eqs[0.0].index)
    rows, windows = [], []
    for w in INTL_WEIGHTS:
        m = metrics(eqs[w], cash)
        row = {"intl_weight": w, "cagr": m["cagr"], "vol": m["vol"], "sharpe": m["sharpe"],
               "max_drawdown": m["max_drawdown"], "worst_calendar_year": m["worst_calendar_year"],
               "n_windows": np.nan, "win_share": np.nan}
        if w > 0:
            rw = rolling_window_sharpes(monthly[w], monthly[0.0], cash_m, WINDOW_YEARS)
            windows.append(pd.DataFrame({"weight": w, "start": rw["start"].dt.date, "end": rw["end"].dt.date,
                                         "sharpe_blend": rw["sharpe_a"], "sharpe_us": rw["sharpe_b"],
                                         "blend_wins": rw["a_wins"]}))
            row["n_windows"] = len(rw)
            row["win_share"] = float(rw["a_wins"].mean()) if len(rw) else np.nan
        rows.append(row)
    table = pd.DataFrame(rows)
    win_df = pd.concat(windows, ignore_index=True)

    # Non-overlapping 10-year windows from the start.
    n = WINDOW_YEARS * 12
    blend, base = monthly[INTL_DECIDING], monthly[0.0]
    blocks = []
    for i in range(0, len(base) - n + 1, n):
        sl = slice(i, i + n)
        blocks.append({"start": base.index[i].date(), "end": base.index[i + n - 1].date(),
                       "sharpe_blend_20": sharpe_monthly(blend.iloc[sl], cash_m.iloc[sl]),
                       "sharpe_us": sharpe_monthly(base.iloc[sl], cash_m.iloc[sl])})
    blocks_df = pd.DataFrame(blocks)

    # block_bootstrap_sharpe_diff annualizes with sqrt(252); these are monthly returns, so rescale.
    scale = np.sqrt(12 / 252)
    point, lo, hi, _ = block_bootstrap_sharpe_diff({"x": blend - cash_m}, {"x": base - cash_m},
                                                   block=BOOT_BLOCK, n_boot=N_BOOT, seed=BOOT_SEED)
    boot = {"point": point * scale, "lo": lo * scale, "hi": hi * scale}

    share = float(table.loc[table["intl_weight"] == INTL_DECIDING, "win_share"].iloc[0])
    verdict = "PASS" if share >= INTL_PASS_FRACTION else "FAIL"
    info = {"start": start, "end": end, "filled": filled, "win_share": share, "verdict": verdict,
            "n_months": len(base), "boot": boot}
    return table, win_df, blocks_df, info

# ---------------------------------------------------------------------------
# Test 3: trend rule
# ---------------------------------------------------------------------------

def _trend_row(us: pd.DataFrame, cash: pd.Series, pos: pd.Series, start: pd.Timestamp, end: pd.Timestamp,
               ord_rate: float, lt_rate: float) -> Dict[str, object]:
    sl = us.loc[start:end]
    c = cash.loc[start:end]
    p = pos.loc[start:end]
    if p.isna().any():
        raise RuntimeError(f"trend position undefined inside {start.date()}..{end.date()}")
    p = p.astype(bool)
    trend = simulate_taxable(sl["price"], sl["div_yield"], c, p, ord_rate, lt_rate, COST_BPS)
    hold = simulate_taxable(sl["price"], sl["div_yield"], c, pd.Series(True, index=p.index), ord_rate, lt_rate,
                            COST_BPS)
    s, e = p.index[0], p.index[-1]
    mdd_t, mdd_h = max_drawdown(trend.equity), max_drawdown(hold.equity)
    cagr_t = cagr(trend.final_after_liquidation, s, e)
    cagr_h = cagr(hold.final_after_liquidation, s, e)
    realized = trend.short_term_gains + trend.long_term_gains
    dd_ok = abs(mdd_t) <= (1.0 - TREND_DD_IMPROVEMENT) * abs(mdd_h)
    ret_ok = cagr_t >= cagr_h - TREND_RETURN_SLACK
    return {
        "start": s.date(), "end": e.date(), "ord_rate": ord_rate, "lt_rate": lt_rate,
        "cagr_trend_before_sale": cagr(float(trend.equity.iloc[-1]), s, e), "cagr_trend_after_sale": cagr_t,
        "cagr_hold_before_sale": cagr(float(hold.equity.iloc[-1]), s, e), "cagr_hold_after_sale": cagr_h,
        "mdd_trend": mdd_t, "mdd_hold": mdd_h, "switches": trend.n_switches,
        "short_term_share": trend.short_term_gains / realized if realized > 0 else np.nan,
        "tax_trend": trend.tax_paid + trend.final_tax, "tax_hold": hold.tax_paid + hold.final_tax,
        "loss_carryforward_trend": trend.loss_carryforward,
        "dd_criterion": dd_ok, "return_criterion": ret_ok, "passes": dd_ok and ret_ok,
    }


def run_trend(assets: Dict[str, Asset], irx: pd.Series, end: pd.Timestamp) -> Tuple[pd.DataFrame, Dict]:
    us_asset = assets["us"]
    us = us_asset.returns.loc[:end]
    cal = calendar_with_start(us, us_asset.first_date)
    cash = cash_returns(irx, cal)
    # Total-return index on the spliced calendar (start level 1.0 on the fund's first close).
    index = pd.concat([pd.Series([1.0], index=[us_asset.first_date]), (1.0 + us["total"]).cumprod()])
    us = pd.concat([pd.DataFrame({"total": [0.0], "price": [0.0], "div_yield": [0.0]},
                                 index=[us_asset.first_date]), us])
    pos = {chk: trend_positions(index, TREND_WINDOW, chk) for chk in ("month_end", "daily")}
    d0 = pos["month_end"].first_valid_index()
    mid_target = d0 + (end - d0) / 2
    mid = us.index[us.index <= mid_target][-1]  # second half starts fresh at this close

    variants: List[Tuple[str, str, Tuple[float, float], pd.Timestamp, pd.Timestamp, bool]] = [
        ("month-end, 24/15 (deciding)", "month_end", TAX_DECIDING, d0, end, True)]
    variants += [(f"month-end, {o * 100:g}/{lt * 100:g}", "month_end", (o, lt), d0, end, False)
                 for o, lt in TAX_SENSITIVITY]
    variants += [
        ("daily check, 24/15", "daily", TAX_DECIDING, d0, end, False),
        ("month-end, 24/15, first half", "month_end", TAX_DECIDING, d0, mid, False),
        ("month-end, 24/15, second half", "month_end", TAX_DECIDING, mid, end, False),
        ("month-end, pre-tax", "month_end", (0.0, 0.0), d0, end, False),
        ("daily check, pre-tax", "daily", (0.0, 0.0), d0, end, False),
    ]
    rows = []
    for label, chk, (o, lt), s, e, deciding in variants:
        rows.append({"variant": label, "check": chk, "deciding": deciding,
                     **_trend_row(us, cash, pos[chk], s, e, o, lt)})
    df = pd.DataFrame(rows)
    dec = df[df["deciding"]].iloc[0]
    info = {"start": d0, "end": end, "mid": mid, "verdict": "PASS" if dec["passes"] else "FAIL", "deciding": dec}
    return df, info

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _fmt_mixes(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "mix (stocks/bonds)": [f"{s * 100:.0f}/{b * 100:.0f}" + (" **<-**" if m else "")
                               for s, b, m in zip(df["stocks"], df["bonds"], df["marked_within_35pct"])],
        "yearly return": df["cagr"].map(lambda x: _pct(x, 2)),
        "after dist. tax": df["cagr_after_dist_tax"].map(lambda x: _pct(x, 2)),
        "volatility": df["vol"].map(_pct),
        "Sharpe": df["sharpe"].map(lambda x: f"{x:.3f}"),
        "max drawdown": df["max_drawdown"].map(_pct),
        "longest under water (days)": df["longest_underwater_days"],
        "worst year": [f"{_pct(v)} ({y})" for v, y in zip(df["worst_calendar_year"], df["worst_year"])],
        "worst 12m": df["worst_12m"].map(_pct),
    })
    for label in EPISODES:
        out[f"loss {label}"] = df[f"dd_{label}"].map(_pct)
    return out


def _fmt_intl(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "international": df["intl_weight"].map(lambda x: f"{x * 100:.0f}%"),
        "yearly return": df["cagr"].map(lambda x: _pct(x, 2)),
        "volatility": df["vol"].map(_pct),
        "Sharpe": df["sharpe"].map(lambda x: f"{x:.3f}"),
        "max drawdown": df["max_drawdown"].map(_pct),
        "worst year": df["worst_calendar_year"].map(_pct),
        "10y windows": df["n_windows"].map(lambda x: "-" if not np.isfinite(x) else f"{int(x)}"),
        "share of windows beating 100% US": df["win_share"].map(_pct),
    })


def _fmt_trend(df: pd.DataFrame) -> pd.DataFrame:
    yn = {True: "yes", False: "no"}
    return pd.DataFrame({
        "variant": df["variant"], "period": [f"{s}..{e}" for s, e in zip(df["start"], df["end"])],
        "trend return (before / after final sale)": [f"{_pct(a, 2)} / {_pct(b, 2)}" for a, b in
                                                     zip(df["cagr_trend_before_sale"], df["cagr_trend_after_sale"])],
        "hold return (before / after final sale)": [f"{_pct(a, 2)} / {_pct(b, 2)}" for a, b in
                                                    zip(df["cagr_hold_before_sale"], df["cagr_hold_after_sale"])],
        "max drawdown trend / hold": [f"{_pct(a)} / {_pct(b)}" for a, b in zip(df["mdd_trend"], df["mdd_hold"])],
        "switches": df["switches"], "short-term share of gains": df["short_term_share"].map(_pct),
        "tax paid trend / hold": [f"{a:.3f} / {b:.3f}" for a, b in zip(df["tax_trend"], df["tax_hold"])],
        "drawdown rule": df["dd_criterion"].map(yn), "return rule": df["return_criterion"].map(yn),
    })


def write_summary(end, overlap_df, mixes, m_info, intl, i_info, blocks, trend, t_info) -> None:
    dec = t_info["deciding"]
    b = i_info["boot"]
    marked = m_info["marked"]
    mark_line = (f"Most stock-heavy mix with max drawdown within {DD_TOLERANCE:.0%}: "
                 f"{marked[0] * 100:.0f}/{marked[1] * 100:.0f} (marked <-)." if marked is not None
                 else f"No mix kept its max drawdown within {DD_TOLERANCE:.0%}.")
    shares = ", ".join(f"{w * 100:.0f}%: {_pct(s)}" for w, s in zip(intl["intl_weight"], intl["win_share"])
                       if w > 0 and w != INTL_DECIDING)
    lines = [
        "# Fund backtests: stock/bond mix, international, 200-day trend", "",
        f"Run {date.today().isoformat()}. Data through {end.date()} (last complete month).", "",
        "## Splice check", "",
        f"Each asset is the older mutual fund up to and including the ETF's first day, the ETF after. "
        f"Stop rule: monthly correlation below {MIN_CORR} or yearly-return gap above {MAX_GAP_POINTS} points.", "",
        _md(overlap_df), "",
        "## Rules set before the run", "",
        f"- **Test 2 (international):** PASS if the {INTL_DECIDING:.0%} international blend has a higher Sharpe than "
        f"100% US stocks in at least two-thirds of rolling {WINDOW_YEARS}-year windows (one per month).",
        f"- **Test 3 (trend):** PASS only if the trend rule's max drawdown is at least {TREND_DD_IMPROVEMENT:.0%} "
        f"smaller than buy-and-hold (after-tax daily equity, before the final sale) **and** its after-tax yearly "
        f"return after the final sale is within {TREND_RETURN_SLACK * 100:g} point of buy-and-hold's.",
        f"- **Test 1 (stock/bond):** no pass rule; the report marks the most stock-heavy mix whose max drawdown "
        f"stayed within {DD_TOLERANCE:.0%}.",
        f"- Fixed inputs: {DD_TOLERANCE:.0%} drawdown tolerance; {INTL_DECIDING:.0%} deciding international weight; "
        f"month-end trend check, {TREND_WINDOW}-day average, trade at the next day's close; federal "
        f"{TAX_DECIDING[0]:.0%} ordinary / {TAX_DECIDING[1]:.0%} long-term with 0% state tax (Florida); "
        f"yearly rebalance on the last trading day of December; {COST_BPS:g} bp cost per unit traded.", "",
        "## Test 1: US stock / US bond mixes", "",
        f"{m_info['start'].date()}..{m_info['end'].date()}. Yearly return compounds over calendar days. "
        f"Volatility and Sharpe (over 3-month T-bills) from monthly returns. "
        f"'After dist. tax' taxes stock dividends at {DIST_TAX['us']:.0%} and bond distributions at "
        f"{DIST_TAX['bonds']:.0%} when paid. Episode losses are the worst peak-to-trough inside "
        + ", ".join(f"{k} ({a}..{z})" for k, (a, z) in EPISODES.items()) + ".", "",
        _md(_fmt_mixes(mixes)), "",
        f"**{mark_line}**", "",
        "## Test 2: international", "",
        f"{i_info['start'].date()}..{i_info['end'].date()}, {i_info['n_months']} monthly returns. "
        f"International share of the stock allocation, the rest US stocks, yearly rebalance. "
        f"Window win share is against the 0% (100% US) portfolio.", "",
        _md(_fmt_intl(intl)), "",
        f"Win share at {INTL_DECIDING:.0%}: **{_pct(i_info['win_share'])}** (needs >= {INTL_PASS_FRACTION:.1%}).", "",
        f"**Verdict (20% international): {i_info['verdict']}**", "",
        f"Not deciding: win share at {shares}.", "",
        f"Non-overlapping {WINDOW_YEARS}-year windows from the start:", "",
        _md(blocks, "{:.3f}") if len(blocks) else "(none fit)", "",
        f"Full-period Sharpe difference, {INTL_DECIDING:.0%} blend minus 100% US: {b['point']:+.3f}, "
        f"95% block-bootstrap interval [{b['lo']:+.3f}, {b['hi']:+.3f}] ({BOOT_BLOCK}-month blocks, {N_BOOT} "
        f"replicates, seed {BOOT_SEED}; annualized from monthly data).", "",
        "## Test 3: 200-day trend rule", "",
        f"In: 100% US stocks. Out: T-bills. Both sides start {t_info['start'].date()}, the first day the month-end "
        f"position is defined; halves split at {t_info['mid'].date()}, each a fresh start. Taxes paid when incurred: "
        f"dividends at the long-term rate, T-bill interest at the ordinary rate, exits by holding period "
        f"(> 365 days long-term), losses carried forward. 'After final sale' sells everything on the last day. "
        f"Tax paid is in units of the starting value (1.0).", "",
        _md(_fmt_trend(trend)), "",
        f"- Drawdown rule: trend {_pct(dec['mdd_trend'])} vs hold {_pct(dec['mdd_hold'])}; needs "
        f"|trend| <= {_pct((1 - TREND_DD_IMPROVEMENT) * abs(dec['mdd_hold']))}: "
        f"**{'met' if dec['dd_criterion'] else 'not met'}**.",
        f"- Return rule: trend {_pct(dec['cagr_trend_after_sale'], 2)} vs hold {_pct(dec['cagr_hold_after_sale'], 2)} "
        f"after the final sale; needs >= {_pct(dec['cagr_hold_after_sale'] - TREND_RETURN_SLACK, 2)}: "
        f"**{'met' if dec['return_criterion'] else 'not met'}**.", "",
        f"**Verdict (month-end, 24/15): {t_info['verdict']}**", "",
        "## Limits", "",
        "- Returns are before inflation.",
        "- Test 1 does not tax rebalancing gains.",
        "- Drawdowns use daily closes.",
        f"- About three independent {WINDOW_YEARS}-year windows exist, so Test 2 is weak evidence either way.",
        "- Pre-ETF history uses the older mutual funds, which cost slightly more than the ETFs.",
        "- Capital-gain distributions are inside Yahoo's dividends, so bond-fund capital gains are taxed at the "
        "ordinary rate here, a slight overstatement.",
        "- Reinvested dividends are treated as part of the entry lot (Test 3).",
        "- Losses offset later gains only, never ordinary income.", "",
        "## Fixes after the first real run", "",
        "- The first real run happened by accident during the build (2026-12-10), before the code was reviewed. "
        "One change followed it: the bold markup of the 'most stock-heavy mix' line in this report. "
        "No rule, input or calculation changed, and the numbers are identical.",
    ]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    raw, irx = load_all()
    end = data_end(raw)
    assets, overlap_df = splice_check(raw, end)
    pd.set_option("display.width", 220)
    print(overlap_df.to_string(index=False))
    bad = overlap_df[overlap_df["ok"] != "yes"]
    if len(bad):
        raise SystemExit(f"STOP: splice check failed for {', '.join(bad['asset'])} "
                         f"(monthly corr < {MIN_CORR} or yearly gap > {MAX_GAP_POINTS} points); no test was run")

    mixes, m_info = run_mixes(assets, irx, end)
    intl, win_df, blocks, i_info = run_international(assets, irx, end)
    trend, t_info = run_trend(assets, irx, end)
    for name, info in (("Test 1", m_info), ("Test 2", i_info)):
        if info["filled"]:
            print(f"{name}: {info['filled']} asset-days missing on the union calendar, treated as zero return")

    OUT.mkdir(parents=True, exist_ok=True)
    mixes.to_csv(OUT / "mixes.csv", index=False)
    win_df.to_csv(OUT / "international_windows.csv", index=False)
    trend.to_csv(OUT / "trend.csv", index=False)
    write_summary(end, overlap_df, mixes, m_info, intl, i_info, blocks, trend, t_info)

    print(_fmt_mixes(mixes).to_string(index=False))
    print(_fmt_intl(intl).to_string(index=False))
    print(_fmt_trend(trend).to_string(index=False))
    marked = m_info["marked"]
    print(f"\nTest 1: most stock-heavy mix within {DD_TOLERANCE:.0%} drawdown: "
          + ("none" if marked is None else f"{marked[0] * 100:.0f}/{marked[1] * 100:.0f}"))
    print(f"Test 2 (20% international): {i_info['verdict']} (win share {_pct(i_info['win_share'])})")
    dec = t_info["deciding"]
    print(f"Test 3 (trend, month-end, 24/15): {t_info['verdict']} (drawdown rule "
          f"{'met' if dec['dd_criterion'] else 'not met'}, return rule {'met' if dec['return_criterion'] else 'not met'})")
    for f in ("mixes.csv", "international_windows.csv", "trend.csv", "summary.md"):
        print(f"Written: {OUT / f}")


if __name__ == "__main__":
    main()
