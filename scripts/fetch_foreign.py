#!/usr/bin/env python3
"""Download the seven foreign indexes for scripts/reentry_foreign.py and check their integrity.

One parquet per index in data/funds/foreign/ (git-ignored) with Date (tz-naive) and Close, kept from
the market's fixed start date to the test's end date. `Close`, not `Adj Close`: Canada's adjusted
series carries an old 0.25% rescaling. This script checks data integrity only and runs no rule.
Requests go through yfinance with its default headers; nothing identifying is sent.

Usage:
    .venv/Scripts/python scripts/fetch_foreign.py [--refresh] [--report-only]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from reentry_foreign import EDGE_DAYS, END, FOREIGN_DIR, MARKETS, file_name  # noqa: E402  (no side effects)

MAX_GAP_DAYS = 20      # longest legitimate closure is well under this (year-end and lunar new year breaks)
MIN_ROWS_PER_YEAR = 230
BIG_MOVE = 0.12        # one-day moves beyond this are listed, not failed


def download(sym: str, start: str, tries: int = 3) -> pd.DataFrame:
    import yfinance as yf
    end_excl = str((pd.Timestamp(END) + pd.Timedelta(days=1)).date())  # yfinance's end is exclusive
    for k in range(tries):
        try:
            h = yf.Ticker(sym).history(start=start, end=end_excl, interval="1d", auto_adjust=False, actions=False)
            if not h.empty:
                h = h.reset_index().rename(columns={h.index.name or "index": "Date"})
                out = h[["Date", "Close"]].copy()
                # Drop the exchange's time zone but keep its local calendar date.
                out["Date"] = pd.to_datetime(out["Date"]).dt.tz_localize(None).dt.normalize()
                out = out[(out["Date"] >= start) & (out["Date"] <= END)]
                return out.sort_values("Date").reset_index(drop=True)
        except Exception as exc:  # network / throttling: retry
            print(f"  {sym}: attempt {k + 1} failed: {type(exc).__name__}")
        time.sleep(2.0 * (k + 1))
    return pd.DataFrame(columns=["Date", "Close"])


def check(label: str, df: pd.DataFrame, start: str) -> dict:
    """Hard failures in 'fail'; things worth a look in 'warn'."""
    fail, warn = [], []
    d = pd.DatetimeIndex(df["Date"])
    c = df["Close"]
    if d.duplicated().any():
        fail.append(f"{int(d.duplicated().sum())} duplicate dates")
    if not d.is_monotonic_increasing:
        fail.append("dates not sorted")
    if c.isna().any():
        fail.append(f"{int(c.isna().sum())} missing closes")
    if (c <= 0).any():
        fail.append("non-positive closes")
    if (d[0] - pd.Timestamp(start)).days > EDGE_DAYS:
        fail.append(f"first row {d[0].date()} is more than {EDGE_DAYS} days after {start}")
    if (pd.Timestamp(END) - d[-1]).days > EDGE_DAYS:
        fail.append(f"last row {d[-1].date()} is more than {EDGE_DAYS} days before {END}")
    gaps = pd.Series(d[1:] - d[:-1], index=d[1:]).dt.days
    if gaps.max() > MAX_GAP_DAYS:
        fail.append(f"{int(gaps.max())}-day gap ending {gaps.idxmax().date()}")
    per_year = pd.Series(1, index=d).groupby(d.year).sum()
    thin = per_year.iloc[1:-1]  # first and last years are part years
    thin = thin[thin < MIN_ROWS_PER_YEAR]
    if len(thin):
        warn.append("thin years: " + ", ".join(f"{y} ({n} rows)" for y, n in thin.items()))
    mv = c.pct_change()
    unchanged = float((mv.dropna() == 0).mean())
    if unchanged > 0.02:
        warn.append(f"{unchanged:.1%} of days unchanged")
    big = [(str(d[i].date()), round(float(v), 4)) for i, v in enumerate(mv) if abs(v) > BIG_MOVE]
    return {"fail": fail, "warn": warn, "big_moves": big, "rows": len(df), "first": str(d[0].date()),
            "last": str(d[-1].date()), "longest_gap_days": int(gaps.max())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download existing files")
    ap.add_argument("--report-only", action="store_true", help="no downloads; check what is on disk")
    args = ap.parse_args()

    FOREIGN_DIR.mkdir(parents=True, exist_ok=True)
    for label, (sym, start) in MARKETS.items():
        path = FOREIGN_DIR / file_name(sym)
        if args.report_only or (path.exists() and not args.refresh):
            continue
        df = download(sym, start)
        if len(df):
            df.to_parquet(path, index=False)
        print(f"fetched {label:10s} {sym:8s} rows={len(df)}")
        time.sleep(0.3)

    absent = [k for k, (s, _) in MARKETS.items() if not (FOREIGN_DIR / file_name(s)).exists()]
    if absent:
        raise SystemExit(f"STOP: no data for {absent}")
    report = {k: check(k, pd.read_parquet(FOREIGN_DIR / file_name(s)), start) for k, (s, start) in MARKETS.items()}
    (FOREIGN_DIR / "_integrity.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    for k, r in report.items():
        print(f"{k:10s} {r['first']} .. {r['last']}  rows={r['rows']:5d}  longest gap={r['longest_gap_days']}d")
    for k, r in report.items():
        for w in r["warn"]:
            print(f"warn {k}: {w}")
        for dt, v in r["big_moves"]:
            print(f"big move {k} {dt} {v:+.1%}")
    bad = {k: r["fail"] for k, r in report.items() if r["fail"]}
    if bad:
        raise SystemExit(f"STOP: integrity failures: {bad}")
    print("integrity: all markets passed")


if __name__ == "__main__":
    main()
