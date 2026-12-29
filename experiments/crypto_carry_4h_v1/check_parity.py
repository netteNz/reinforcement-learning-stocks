"""Data parity: daily bars rebuilt from 4h against v1's daily panel (56 coins, before the holdout).

    python -m experiments.crypto_carry_4h_v1.check_parity [--panel <panel.parquet>]

Compares raw data columns only. No returns or scores are read or computed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.crypto_carry_4h_v1.fetch_data import ARTIFACTS_DIR, DATA_END, PANEL_FILE
from experiments.crypto_carry_4h_v1.panel import base_symbol
from experiments.crypto_carry_v1.fetch_data import UNIVERSE_56, binance_to_dashboard_symbol
from experiments.crypto_carry_v2.spec import V1_PANEL_PATH

COLUMNS = ("close", "quote_volume", "funding_1d", "basis_close", "taker_buy_ratio")
REL_TOL = 1e-6
ABS_TOL = 1e-9
SHOWN = 5
BREAK_RATIO = 5.0


def load(path: Path, symbols: list[str]) -> pd.DataFrame:
    """Read only pre-holdout rows: the filter is applied inside the parquet reader."""
    frame = pd.read_parquet(
        path,
        columns=["timestamp", "symbol", *COLUMNS],
        filters=[("timestamp", "<", DATA_END)],
    )
    frame["symbol"] = base_symbol(frame["symbol"])
    frame = frame.loc[frame["symbol"].isin(symbols)].reset_index(drop=True)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).dt.as_unit("ns")
    return frame


def compare(rebuilt: pd.DataFrame, daily: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int], pd.DataFrame]:
    """(per-column summary, rows on one side only, largest differences). v1 is limited to the
    symbols and dates the rebuilt panel covers, so a partial build can be checked."""
    daily = daily.loc[daily["symbol"].isin(rebuilt["symbol"])]
    daily = daily.loc[daily["timestamp"].between(rebuilt["timestamp"].min(), rebuilt["timestamp"].max())]
    merged = rebuilt.merge(daily, on=["timestamp", "symbol"], how="outer", suffixes=("_4h", "_1d"), indicator=True)
    sides = {
        "only_in_4h": int((merged["_merge"] == "left_only").sum()),
        "only_in_v1": int((merged["_merge"] == "right_only").sum()),
    }
    both = merged.loc[merged["_merge"] == "both"]
    summary, worst = [], []
    for column in COLUMNS:
        a, b = both[f"{column}_4h"].to_numpy(dtype=float), both[f"{column}_1d"].to_numpy(dtype=float)
        diff = np.abs(a - b)
        one_nan = np.isnan(a) != np.isnan(b)
        bad = one_nan | (diff > ABS_TOL + REL_TOL * np.abs(b))
        rel = diff / np.where(np.abs(b) > 0, np.abs(b), 1.0)
        summary.append(
            {
                "column": column,
                "compared": len(both),
                "mismatches": int(bad.sum()),
                "nan_on_one_side": int(one_nan.sum()),
                "max_abs_diff": float(np.nanmax(diff)) if np.isfinite(diff).any() else 0.0,
                "max_rel_diff": float(np.nanmax(rel)) if np.isfinite(rel).any() else 0.0,
            }
        )
        rows = both.loc[bad, ["timestamp", "symbol"]].assign(
            column=column, rebuilt=a[bad], v1=b[bad], abs_diff=diff[bad]
        )
        worst.append(rows.nlargest(SHOWN, "abs_diff"))
    return pd.DataFrame(summary), sides, pd.concat(worst, ignore_index=True)


def price_breaks(path: Path) -> pd.DataFrame:
    """Consecutive daily closes of one listing more than BREAK_RATIO apart, to review by hand."""
    frame = pd.read_parquet(
        path, columns=["timestamp", "symbol", "close"], filters=[("timestamp", "<", DATA_END)]
    ).sort_values(["symbol", "timestamp"])
    frame["previous"] = frame.groupby("symbol")["close"].shift()
    frame["ratio"] = frame["close"] / frame["previous"]
    return frame.loc[(frame["ratio"] > BREAK_RATIO) | (frame["ratio"] < 1 / BREAK_RATIO)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare the 4h-built daily bars with v1's daily panel.")
    parser.add_argument("--panel", type=Path, default=ARTIFACTS_DIR / PANEL_FILE)
    args = parser.parse_args(argv)
    symbols = [binance_to_dashboard_symbol(s) for s in UNIVERSE_56]
    for path in (args.panel, V1_PANEL_PATH):
        if not path.exists():
            print(f"ERROR: {path} does not exist", file=sys.stderr)
            return 1
    rebuilt = load(args.panel, symbols)
    if rebuilt.empty:
        print("ERROR: the rebuilt panel has none of the 56 coins", file=sys.stderr)
        return 1
    summary, sides, worst = compare(rebuilt, load(V1_PANEL_PATH, symbols))
    print(f"{rebuilt['symbol'].nunique()} of {len(symbols)} coins, rows before {DATA_END.date()}")
    print(summary.to_string(index=False))
    print(f"Rows only in the 4h build: {sides['only_in_4h']}; only in v1: {sides['only_in_v1']}")
    if not worst.empty:
        print(f"Largest differences (up to {SHOWN} per column):")
        print(worst.to_string(index=False))
    breaks = price_breaks(args.panel)
    print(f"Daily closes that moved more than {BREAK_RATIO:.0f}x (all coins): {len(breaks)}")
    if not breaks.empty:
        print(breaks.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
