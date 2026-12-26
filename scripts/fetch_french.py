#!/usr/bin/env python3
"""Download the Ken French daily factors file and store the US market total return and T-bill rate.

Writes data/funds/french_daily.parquet (git-ignored) with Date, mkt = (Mkt-RF + RF) / 100 and
rf = RF / 100, both daily decimal returns, from 1926-07-01. Rows before 1993-03 are the unseen
test period of scripts/reentry_test.py: this script checks data integrity only and runs no rule.
The request carries a generic User-Agent; nothing identifying is sent.

Usage:
    .venv/Scripts/python scripts/fetch_french.py [--refresh]
"""
from __future__ import annotations

import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FUNDS_DIR = ROOT / "data" / "funds"
OUT_FILE = FUNDS_DIR / "french_daily.parquet"
URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip"
FIRST_DATE = pd.Timestamp("1926-07-01")
HOLDOUT_END = pd.Timestamp("1993-02-26")
MAX_GAP_DAYS = 12   # the March 1933 bank holiday is the longest legitimate gap


def parse(text: str) -> pd.DataFrame:
    """Keep only data rows: an 8-digit date and five fields. Drops the header and copyright lines."""
    rows = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 5 and len(parts[0]) == 8 and parts[0].isdigit():
            rows.append((parts[0], float(parts[1]), float(parts[4])))
    df = pd.DataFrame(rows, columns=["Date", "mkt_rf", "rf_pct"])
    df["Date"] = pd.to_datetime(df["Date"], format="%Y%m%d")
    return pd.DataFrame({"Date": df["Date"], "mkt": (df["mkt_rf"] + df["rf_pct"]) / 100.0, "rf": df["rf_pct"] / 100.0})


def check(df: pd.DataFrame) -> list[str]:
    fail = []
    d = pd.DatetimeIndex(df["Date"])
    if d.duplicated().any() or not d.is_monotonic_increasing:
        fail.append("dates duplicated or unsorted")
    if d[0] != FIRST_DATE:
        fail.append(f"first date {d[0].date()}, expected {FIRST_DATE.date()}")
    if HOLDOUT_END not in d:
        fail.append(f"{HOLDOUT_END.date()} missing")
    if df[["mkt", "rf"]].isna().any().any():
        fail.append("NaN values")
    # Missing values in this library are coded -99.99 or -999 (percent).
    if (df["mkt"] <= -0.9).any() or (df["rf"] < 0).any():
        fail.append("sentinel or negative values")
    gaps = pd.Series(d[1:] - d[:-1], index=d[1:]).dt.days
    if gaps.max() > MAX_GAP_DAYS:
        fail.append(f"{int(gaps.max())}-day gap ending {gaps.idxmax().date()}")
    return fail


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download an existing file")
    args = ap.parse_args()
    if OUT_FILE.exists() and not args.refresh:
        df = pd.read_parquet(OUT_FILE)
        print(f"{OUT_FILE.name} already present")
    else:
        req = urllib.request.Request(URL, headers={"User-Agent": "python-urllib"})
        raw = urllib.request.urlopen(req, timeout=60).read()
        z = zipfile.ZipFile(io.BytesIO(raw))
        df = parse(z.read(z.namelist()[0]).decode("latin-1"))
    fail = check(df)
    if fail:
        raise SystemExit(f"STOP: integrity failures: {fail}")
    FUNDS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_FILE, index=False)
    d = pd.DatetimeIndex(df["Date"])
    pre = int((d <= HOLDOUT_END).sum())
    print(f"rows {len(df)}  {d[0].date()} .. {d[-1].date()}  (through {HOLDOUT_END.date()}: {pre})")
    print("integrity: passed")


if __name__ == "__main__":
    main()
