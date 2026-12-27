#!/usr/bin/env python3
"""Download the fund-backtest symbols from Yahoo and write an integrity report.

One parquet per symbol in data/funds/ (git-ignored) with Date, Close, Adj Close, Dividends.
Prices are NOT auto-adjusted: the tax model needs the price return and the distributions
separately. Resumable: existing files are not re-fetched unless --refresh.
Requests go through yfinance with its default headers; nothing identifying is sent.

Usage:
    .venv/Scripts/python scripts/fetch_funds.py [--refresh] [--report-only]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FUNDS_DIR = ROOT / "data" / "funds"

IRX = "^IRX"                       # 3-month T-bill yield, annual percent
REFERENCE = "VTSMX"                # longest stock-fund history; its dates are the calendar
SYMBOLS = ["VTI", "VTSMX", "VXUS", "VGTSX", "BND", "VBMFX", IRX]
BOND_FUNDS = {"BND", "VBMFX"}
START = "1986-01-01"               # before VBMFX's first day, the oldest fund used
COLS = ["Date", "Close", "Adj Close", "Dividends"]
MAX_MISSING_FRAC = 0.01            # dates absent vs the reference calendar, from the symbol's own start
BIG_MOVE = {"stock": 0.15, "bond": 0.06}   # one-day Close moves beyond this are listed, not failed
MAX_GAP_DAYS = 7                   # the 2001-09-11 closure is the longest legitimate gap


def fname(sym: str) -> str:
    return sym.replace("^", "_") + ".parquet"


def download(sym: str, end: str, tries: int = 3) -> pd.DataFrame:
    import yfinance as yf
    for k in range(tries):
        try:
            h = yf.Ticker(sym).history(start=START, end=end, interval="1d", auto_adjust=False, actions=True)
            if not h.empty:
                h = h.reset_index().rename(columns={h.index.name or "index": "Date"})
                if "Dividends" not in h:   # an index has no distributions
                    h["Dividends"] = 0.0
                out = h[COLS].copy()
                out["Date"] = pd.to_datetime(out["Date"]).dt.tz_localize(None).dt.normalize()
                return out.sort_values("Date").reset_index(drop=True)
        except Exception as exc:  # network / throttling: retry
            print(f"  {sym}: attempt {k + 1} failed: {type(exc).__name__}")
        time.sleep(2.0 * (k + 1))
    return pd.DataFrame(columns=COLS)


def check_symbol(sym: str, df: pd.DataFrame, ref_dates: pd.DatetimeIndex) -> dict:
    """Hard failures go in 'fail'; things worth a look but not grounds to stop go in 'warn'."""
    fail, warn = [], []
    d = pd.DatetimeIndex(df["Date"])
    if d.duplicated().any():
        fail.append(f"{int(d.duplicated().sum())} duplicate dates")
    if not d.is_monotonic_increasing:
        fail.append("dates not sorted")
    if df[["Close", "Adj Close"]].isna().any().any():
        fail.append("NaN prices")
    if df["Dividends"].isna().any() or (df["Dividends"] < 0).any():
        fail.append("NaN or negative distributions")
    gaps = pd.Series(d[1:] - d[:-1], index=d[1:]).dt.days
    if len(gaps) and gaps.max() > MAX_GAP_DAYS:
        fail.append(f"{int(gaps.max())}-day gap ending {gaps.idxmax().date()}")
    big: list = []
    if sym == IRX:
        # A yield, not a price: slightly negative values are real (March 2020) and kept.
        neg = int((df["Close"] < 0).sum())
        if neg:
            warn.append(f"{neg} negative yields (kept)")
        if df["Close"].abs().max() > 25:
            fail.append("yield outside +/-25%: units are not annual percent")
    else:
        if (df[["Close", "Adj Close"]] <= 0).any().any():
            fail.append("non-positive prices")
        limit = BIG_MOVE["bond" if sym in BOND_FUNDS else "stock"]
        mv = df.set_index("Date")["Close"].pct_change().dropna()
        big = [(str(i.date()), round(float(v), 4)) for i, v in mv[mv.abs() > limit].items()]
        # Total return rebuilt from Close + Dividends must agree with Adj Close, or the
        # distributions cannot be trusted for the tax model.
        c, a = df["Close"].to_numpy(), df["Adj Close"].to_numpy()
        rebuilt = (c[1:] + df["Dividends"].to_numpy()[1:]) / c[:-1] - 1.0
        worst = float(abs(rebuilt - (a[1:] / a[:-1] - 1.0)).max())
        if worst > 2e-3:
            fail.append(f"Close+Dividends disagrees with Adj Close by up to {worst:.2e} in a day")
    # Calendar agreement, judged from this symbol's own first date.
    ref = ref_dates[ref_dates >= d.min()]
    missing = ref.difference(d)
    if len(ref) and len(missing) / len(ref) > MAX_MISSING_FRAC:
        fail.append(f"{len(missing)} dates missing vs {REFERENCE}")
    elif len(missing):
        warn.append(f"{len(missing)} dates missing vs {REFERENCE} (forward-filled on use)")
    return {"fail": fail, "warn": warn, "big_moves": big, "rows": len(df),
            "first": str(d.min().date()), "last": str(d.max().date()),
            "distributions": int((df["Dividends"] > 0).sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download existing files")
    ap.add_argument("--report-only", action="store_true", help="no downloads; check what is on disk")
    args = ap.parse_args()

    FUNDS_DIR.mkdir(parents=True, exist_ok=True)
    # Exclusive end: today's row is incomplete (mutual-fund NAVs publish after the close).
    end = str(pd.Timestamp.today().normalize().date())
    for s in SYMBOLS:
        path = FUNDS_DIR / fname(s)
        if args.report_only or (path.exists() and not args.refresh):
            continue
        df = download(s, end)
        if len(df):
            df.to_parquet(path, index=False)
        print(f"fetched {s:6s} rows={len(df)}")
        time.sleep(0.3)

    absent = [s for s in SYMBOLS if not (FUNDS_DIR / fname(s)).exists()]
    if absent:
        raise SystemExit(f"STOP: no data for {absent}")
    frames = {s: pd.read_parquet(FUNDS_DIR / fname(s)) for s in SYMBOLS}
    ref_dates = pd.DatetimeIndex(frames[REFERENCE]["Date"])
    report = {s: check_symbol(s, df, ref_dates) for s, df in frames.items()}
    (FUNDS_DIR / "_integrity.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (FUNDS_DIR / "_meta.json").write_text(json.dumps({
        "symbols": SYMBOLS, "fetched_end_exclusive": end,
        "last_date": str(max(pd.Timestamp(r["last"]) for r in report.values()).date()),
    }, indent=1), encoding="utf-8")

    for s, r in report.items():
        print(f"{s:6s} {r['first']} .. {r['last']}  rows={r['rows']:5d}  distributions={r['distributions']}")
    for s, r in report.items():
        for w in r["warn"]:
            print(f"warn {s}: {w}")
        for dt, v in r["big_moves"]:
            print(f"big move {s} {dt} {v:+.1%}")
    bad = {s: r["fail"] for s, r in report.items() if r["fail"]}
    if bad:
        raise SystemExit(f"STOP: integrity failures: {bad}")
    print("integrity: all symbols passed")


if __name__ == "__main__":
    main()
