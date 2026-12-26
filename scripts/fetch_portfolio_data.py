#!/usr/bin/env python3
"""Download Track A portfolio-policy data into git-ignored data/funds/.

1. US CPI-U monthly (not seasonally adjusted, FRED CPIAUCNS) -> data/funds/cpi_monthly.parquet
2. Vanguard tax-exempt municipal bond funds (VTEB ETF + VWITX mutual fund) via yfinance ->
   data/funds/VTEB.parquet, data/funds/VWITX.parquet

Writes data/funds/_portfolio_integrity.json with row counts, ranges, warnings, and the
VTEB/VWITX overlap check. Resumable: skips existing files unless --refresh.

Usage:
    .venv/Scripts/python scripts/fetch_portfolio_data.py [--refresh] [--report-only]
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fund_backtest import FUNDS_DIR, load_fund, overlap_stats  # noqa: E402

CPI_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCNS"
CPI_FILE = "cpi_monthly.parquet"
MUNI_SYMBOLS = ("VTEB", "VWITX")
START = "1986-01-01"
COLS = ["Date", "Close", "Adj Close", "Dividends"]
BIG_MOVE_BOND = 0.06
MAX_GAP_DAYS_FUND = 7
MAX_GAP_DAYS_CPI = 35
MIN_MUNI_CORR = 0.90


def fname(sym: str) -> str:
    return sym.replace("^", "_") + ".parquet"


def parse_cpi_csv(raw: str) -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(io.StringIO(raw))
    date_col = "observation_date" if "observation_date" in df.columns else "DATE"
    if date_col not in df.columns or "CPIAUCNS" not in df.columns:
        raise ValueError(f"Unexpected FRED CSV columns: {list(df.columns)}")
    out = (
        pd.DataFrame({
            "Date": pd.to_datetime(df[date_col]).dt.normalize(),
            "cpi": pd.to_numeric(df["CPIAUCNS"], errors="coerce"),
        })
        .sort_values("Date")
        .drop_duplicates("Date")
        .reset_index(drop=True)
    )
    missing_mask = out["cpi"].isna()
    interpolated: list[str] = []
    if missing_mask.any():
        # Only interpolate isolated missing months (adjacent valid neighbors), leaving multi-month gaps to fail check_cpi.
        out["cpi"] = out["cpi"].interpolate(method="linear", limit=1, limit_area="inside")
        interpolated = [str(d.date()) for d in out.loc[missing_mask & out["cpi"].notna(), "Date"]]
    return out.dropna(subset=["cpi"]).reset_index(drop=True), interpolated


def download_cpi(tries: int = 3) -> tuple[pd.DataFrame, list[str]]:
    last_exc: Exception | None = None
    for k in range(tries):
        try:
            req = urllib.request.Request(
                CPI_URL,
                headers={"User-Agent": "Mozilla/5.0 (compatible; portfolio-policy-research/1.0)"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read().decode("utf-8")
            out, interpolated = parse_cpi_csv(raw)
            if not out.empty:
                return out, interpolated
        except Exception as exc:  # network / throttling: retry
            last_exc = exc
            print(f"  CPIAUCNS: attempt {k + 1} failed: {type(exc).__name__}: {exc}")
        time.sleep(2.0 * (k + 1))
    raise SystemExit(f"STOP: failed to fetch CPIAUCNS ({last_exc})")


def download_fund(sym: str, end: str, tries: int = 3) -> pd.DataFrame:
    import yfinance as yf

    for k in range(tries):
        try:
            h = yf.Ticker(sym).history(start=START, end=end, interval="1d", auto_adjust=False, actions=True)
            if not h.empty:
                h = h.reset_index().rename(columns={h.index.name or "index": "Date"})
                if "Dividends" not in h:
                    h["Dividends"] = 0.0
                out = h[COLS].copy()
                out["Date"] = pd.to_datetime(out["Date"]).dt.tz_localize(None).dt.normalize()
                return out.sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
        except Exception as exc:  # network / throttling: retry
            print(f"  {sym}: attempt {k + 1} failed: {type(exc).__name__}")
        time.sleep(2.0 * (k + 1))
    return pd.DataFrame(columns=COLS)


def check_cpi(df: pd.DataFrame) -> dict:
    fail, warn = [], []
    d = pd.DatetimeIndex(df["Date"])
    if d.duplicated().any():
        fail.append(f"{int(d.duplicated().sum())} duplicate dates")
    if not d.is_monotonic_increasing:
        fail.append("dates not sorted")
    v = df["cpi"].to_numpy(dtype=float)
    if not (np.isfinite(v).all() and (v > 0).all()):
        fail.append("CPI contains NaN, inf, or non-positive values")
    gaps = pd.Series(d[1:] - d[:-1], index=d[1:]).dt.days
    if len(gaps) and gaps.max() > MAX_GAP_DAYS_CPI:
        fail.append(f"{int(gaps.max())}-day gap ending {gaps.idxmax().date()}")
    if d.min() > pd.Timestamp("1926-01-01"):
        fail.append(f"CPI starts at {d.min().date()}, after 1926-01-01")
    if d.max().year < 2026:
        fail.append(f"CPI ends at {d.max().date()}, before 2026")
    return {
        "fail": fail,
        "warn": warn,
        "rows": int(len(df)),
        "first": str(d.min().date()),
        "last": str(d.max().date()),
    }


def check_muni(sym: str, df: pd.DataFrame) -> dict:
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
    if (df[["Close", "Adj Close"]] <= 0).any().any():
        fail.append("non-positive prices")
    gaps = pd.Series(d[1:] - d[:-1], index=d[1:]).dt.days
    if len(gaps) and gaps.max() > MAX_GAP_DAYS_FUND:
        fail.append(f"{int(gaps.max())}-day gap ending {gaps.idxmax().date()}")
    mv = df.set_index("Date")["Close"].pct_change().dropna()
    big = [(str(i.date()), round(float(v), 4)) for i, v in mv[mv.abs() > BIG_MOVE_BOND].items()]
    # Compare Close + Dividends against Adj Close; record minor cap-gain drift as warning
    c, a = df["Close"].to_numpy(dtype=float), df["Adj Close"].to_numpy(dtype=float)
    rebuilt = (c[1:] + df["Dividends"].to_numpy(dtype=float)[1:]) / c[:-1] - 1.0
    diff = np.abs(rebuilt - (a[1:] / a[:-1] - 1.0))
    worst_idx = int(np.argmax(diff))
    worst = float(diff[worst_idx])
    if worst > 2e-3:
        warn.append(
            f"Close+Dividends differs from Adj Close by {worst:.2e} on {d[worst_idx + 1].date()}"
        )
    return {
        "fail": fail,
        "warn": warn,
        "big_moves": big,
        "worst_adj_drift": round(worst, 6),
        "rows": int(len(df)),
        "first": str(d.min().date()),
        "last": str(d.max().date()),
        "distributions": int((df["Dividends"] > 0).sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download existing files")
    ap.add_argument("--report-only", action="store_true", help="no downloads; check files on disk")
    ap.add_argument("--cpi-csv", type=Path, default=None, help="parse a locally downloaded CPIAUCNS CSV instead of fetching")
    args = ap.parse_args()

    FUNDS_DIR.mkdir(parents=True, exist_ok=True)
    end = str(pd.Timestamp.today().normalize().date())

    cpi_path = FUNDS_DIR / CPI_FILE
    interpolated_cpi: list[str] = []
    if not args.report_only and (args.refresh or not cpi_path.exists() or args.cpi_csv is not None):
        if args.cpi_csv is not None:
            cpi_df, interpolated_cpi = parse_cpi_csv(args.cpi_csv.read_text(encoding="utf-8"))
            print(f"loaded CPIAUCNS from {args.cpi_csv} rows={len(cpi_df)} interpolated={interpolated_cpi}")
        else:
            cpi_df, interpolated_cpi = download_cpi()
            print(f"fetched CPIAUCNS rows={len(cpi_df)} interpolated={interpolated_cpi}")
        cpi_df.to_parquet(cpi_path, index=False)

    for s in MUNI_SYMBOLS:
        path = FUNDS_DIR / fname(s)
        if not args.report_only and (args.refresh or not path.exists()):
            df = download_fund(s, end)
            if len(df):
                df.to_parquet(path, index=False)
            print(f"fetched {s:6s} rows={len(df)}")
            time.sleep(0.3)

    if not cpi_path.exists():
        raise SystemExit(f"STOP: missing {cpi_path}")
    absent = [s for s in MUNI_SYMBOLS if not (FUNDS_DIR / fname(s)).exists()]
    if absent:
        raise SystemExit(f"STOP: no data for {absent}")

    cpi_df = pd.read_parquet(cpi_path)
    muni_frames = {s: load_fund(s, FUNDS_DIR) for s in MUNI_SYMBOLS}
    muni_raw = {s: pd.read_parquet(FUNDS_DIR / fname(s)) for s in MUNI_SYMBOLS}

    report: dict = {"CPIAUCNS": check_cpi(cpi_df)}
    if interpolated_cpi:
        report["CPIAUCNS"]["warn"].append(f"linearly interpolated isolated missing month(s): {', '.join(interpolated_cpi)}")
    for s in MUNI_SYMBOLS:
        report[s] = check_muni(s, muni_raw[s])

    ov = overlap_stats(muni_frames["VTEB"], muni_frames["VWITX"])
    report["muni_overlap"] = {
        "start": str(ov["start"].date()),
        "end": str(ov["end"].date()),
        "n_days": int(ov["n_days"]),
        "monthly_corr": round(float(ov["monthly_corr"]), 6),
        "cagr_etf": round(float(ov["cagr_etf"]), 6),
        "cagr_fund": round(float(ov["cagr_fund"]), 6),
        "gap_points": round(float(ov["gap_points"]), 4),
        "ok": bool(ov["monthly_corr"] >= MIN_MUNI_CORR),
    }

    (FUNDS_DIR / "_portfolio_integrity.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"CPIAUCNS {report['CPIAUCNS']['first']} .. {report['CPIAUCNS']['last']}  rows={report['CPIAUCNS']['rows']}")
    for s in MUNI_SYMBOLS:
        r = report[s]
        print(f"{s:6s}   {r['first']} .. {r['last']}  rows={r['rows']:5d}  distributions={r['distributions']}  worst_adj_drift={r['worst_adj_drift']}")
        for w in r["warn"]:
            print(f"  warn {s}: {w}")
        for dt, mv in r["big_moves"]:
            print(f"  big move {s} {dt} {mv:+.1%}")
    mo = report["muni_overlap"]
    print(f"overlap VTEB/VWITX {mo['start']} .. {mo['end']}  days={mo['n_days']}  monthly_corr={mo['monthly_corr']:.4f}  cagr_etf={mo['cagr_etf']*100:.2f}%  cagr_fund={mo['cagr_fund']*100:.2f}%  gap={mo['gap_points']:.3f} pts")

    bad = {k: v["fail"] for k, v in report.items() if isinstance(v, dict) and v.get("fail")}
    if not mo["ok"]:
        bad["muni_overlap"] = [f"monthly_corr {mo['monthly_corr']:.4f} < {MIN_MUNI_CORR}"]
    if bad:
        raise SystemExit(f"STOP: integrity failures: {bad}")
    print("integrity: all portfolio data passed")


if __name__ == "__main__":
    main()
