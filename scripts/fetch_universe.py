#!/usr/bin/env python3
"""Download the stage-3 universe from Yahoo (adjusted daily OHLCV) and write an integrity report.

One parquet per symbol in data/universe/. Resumable: existing files are not re-fetched. Failing
symbols are dropped and reported, never patched. Fewer than 90 surviving tickers is a stop.
Requests go through yfinance with its default headers; nothing identifying is sent.

Usage:
    .venv/Scripts/python scripts/fetch_universe.py [--refresh] [--report-only]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.feature_panel import (  # noqa: E402
    OHLCV, SPY, UNIVERSE_DIR, UNIVERSE_JSON, VIX, all_symbols, holdout_cutoff, load_universe, read_symbol,
)

START = "2015-01-02"
MIN_SURVIVORS = 90
MAX_MISSING_FRAC = 0.01   # dates absent vs SPY's calendar
BIG_MOVE = 0.40


def fname(sym: str) -> str:
    return sym.replace("^", "_") + ".parquet"


def download(sym: str, end: str, tries: int = 3) -> pd.DataFrame:
    import yfinance as yf
    for k in range(tries):
        try:
            h = yf.Ticker(sym).history(start=START, end=end, interval="1d", auto_adjust=True, actions=False)
            if not h.empty:
                h = h.reset_index().rename(columns={h.index.name or "index": "Date"})
                out = h[["Date", *OHLCV]].copy()
                out["Date"] = pd.to_datetime(out["Date"]).dt.tz_localize(None).dt.normalize()
                return out
        except Exception as exc:  # network / throttling: retry
            print(f"  {sym}: attempt {k + 1} failed: {type(exc).__name__}")
        time.sleep(2.0 * (k + 1))
    return pd.DataFrame(columns=["Date", *OHLCV])


def check_symbol(sym: str, df: pd.DataFrame, spy_dates: pd.DatetimeIndex) -> dict:
    """Hard failures go in 'fail'; things worth a look but not grounds to drop go in 'warn'."""
    fail, warn = [], []
    d = pd.DatetimeIndex(df["Date"])
    if d.duplicated().any():
        fail.append(f"{int(d.duplicated().sum())} duplicate dates")
    if not d.is_monotonic_increasing:
        fail.append("dates not sorted")
    px = df[["Open", "High", "Low", "Close"]]
    if px.isna().any().any():
        fail.append(f"{int(px.isna().sum().sum())} NaN prices")
    if (px <= 0).any().any():
        fail.append(f"{int((px <= 0).sum().sum())} non-positive prices")
    # The VIX is an index: its volume is meaningless, so no volume checks on it.
    if sym != VIX:
        if df["Volume"].isna().any():
            fail.append("NaN volume")
        zero = int((df["Volume"] == 0).sum())
        if zero:
            warn.append(f"{zero} zero-volume bars")
    missing = spy_dates.difference(d)
    frac = len(missing) / len(spy_dates)
    if frac > MAX_MISSING_FRAC:
        fail.append(f"{len(missing)} dates missing vs SPY ({frac:.1%}; first {missing.min().date()})")
    elif len(missing):
        warn.append(f"{len(missing)} dates missing vs SPY")
    extra = d.difference(spy_dates)
    if len(extra):
        warn.append(f"{len(extra)} dates not in SPY calendar (ignored on alignment)")
    c = df.set_index("Date")["Close"].sort_index()
    mv = c.pct_change().dropna()
    big = [(str(i.date()), round(float(v), 3)) for i, v in mv[mv.abs() > BIG_MOVE].items()]
    return {"fail": fail, "warn": warn, "big_moves": big, "rows": len(df),
            "first": str(d.min().date()), "last": str(d.max().date())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download existing files")
    ap.add_argument("--report-only", action="store_true", help="no downloads; check what is on disk")
    args = ap.parse_args()

    universe = load_universe(UNIVERSE_JSON)
    UNIVERSE_DIR.mkdir(parents=True, exist_ok=True)
    end = str(pd.Timestamp.today().normalize().date())  # exclusive: today's bar may be incomplete
    syms = all_symbols(universe)
    for s in syms:
        path = UNIVERSE_DIR / fname(s)
        if args.report_only or (path.exists() and not args.refresh):
            continue
        df = download(s, end)
        if len(df):
            df.to_parquet(path, index=False)
        print(f"fetched {s:6s} rows={len(df)}")
        time.sleep(0.3)

    report, frames, absent = {}, {}, []
    for s in syms:
        if not (UNIVERSE_DIR / fname(s)).exists():
            absent.append(s); continue
        frames[s] = read_symbol(UNIVERSE_DIR, s)
    if SPY not in frames or VIX not in frames:
        raise SystemExit("STOP: SPY or ^VIX missing")
    spy_dates = pd.DatetimeIndex(frames[SPY]["Date"])
    for s, df in frames.items():
        report[s] = check_symbol(s, df, spy_dates)
    bad = {s for s, r in report.items() if r["fail"]}
    if SPY in bad or VIX in bad:
        raise SystemExit(f"STOP: SPY/VIX failed integrity: {report[SPY]['fail']} {report[VIX]['fail']}")
    dropped = {s: "no data" for s in absent} | {s: "; ".join(report[s]["fail"]) for s in bad}
    # A sector whose ETF is gone cannot define a target for its stocks.
    for etf, names in universe.items():
        if etf in dropped:
            for t in names:
                dropped.setdefault(t, f"sector ETF {etf} dropped")
    kept = [s for s in frames if s not in dropped]
    stocks = [t for ts in universe.values() for t in ts if t in kept]

    last = pd.Timestamp(spy_dates.max())
    meta = {"kept": kept, "dropped": dropped, "start": START, "last_date": str(last.date()),
            "dev_cutoff": str(holdout_cutoff(last).date()), "n_stocks": len(stocks)}
    meta_path = UNIVERSE_DIR / "_meta.json"
    if meta_path.exists():  # freeze the holdout boundary from the first download
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["dev_cutoff"] = old["dev_cutoff"]
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (UNIVERSE_DIR / "_integrity.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    print(f"\nsymbols on disk {len(frames)}/{len(syms)}; absent: {absent or 'none'}")
    print(f"SPY calendar {spy_dates.min().date()} .. {last.date()}  ({len(spy_dates)} bars); dev cutoff {meta['dev_cutoff']}")
    print(f"stocks kept {len(stocks)} / {sum(len(v) for v in universe.values())}")
    for s, why in dropped.items():
        print(f"DROPPED {s}: {why}")
    for s, r in report.items():
        for w in r["warn"]:
            print(f"warn {s}: {w}")
    print("one-day moves over 40% (kept or dropped):")
    n = 0
    for s, r in report.items():
        for dt, v in r["big_moves"]:
            print(f"  {s} {dt} {v:+.1%}"); n += 1
    print(f"  total {n}")
    print("rows per symbol: min %d max %d" % (min(r["rows"] for r in report.values()), max(r["rows"] for r in report.values())))
    if len(stocks) < MIN_SURVIVORS:
        raise SystemExit(f"STOP: only {len(stocks)} surviving tickers (< {MIN_SURVIVORS})")


if __name__ == "__main__":
    main()
