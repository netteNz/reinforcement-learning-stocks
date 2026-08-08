"""Compare a refreshed-data experiment sweep against the current production baseline.

experiment_leaderboard_history.csv is an append-only log with duplicate/conflicting rows per
seed -- a naive "last row per seed" baseline pick can land on a collapsed re-run instead of the
row that actually got a ticker promoted (observed for MU: the most recent seed-3/42 rows are
collapsed even though earlier rows are what's currently in production). select_baseline_rows()
filters out collapse rows before picking, so the comparison reflects the real champion behavior.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

METRICS = [
    "test_sharpe_ratio",
    "test_alpha_vs_qqq",
    "test_actionable_accuracy",
    "test_trade_win_rate",
    "test_trade_rate",
]


def load_ensemble_config(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def is_collapsed_row(row: pd.Series) -> bool:
    return row.get("test_actionable_accuracy", 0) == 0 and row.get("test_trade_rate", 0) == 0


def select_baseline_rows(df: pd.DataFrame, ticker: str, run_label: str, seeds: list[int]) -> pd.DataFrame:
    """Pick one row per seed: the most recent non-collapsed row, falling back to the most
    recent row overall if every historical attempt for that seed collapsed (e.g. AMD)."""
    subset = df[(df["ticker"].str.upper() == ticker.upper()) & (df["run_label"] == run_label)]
    rows = []
    for seed in seeds:
        seed_rows = subset[subset["seed"] == seed]
        if seed_rows.empty:
            continue
        non_collapsed = seed_rows[~seed_rows.apply(is_collapsed_row, axis=1)]
        chosen = non_collapsed.iloc[-1] if not non_collapsed.empty else seed_rows.iloc[-1]
        rows.append(chosen)
    return pd.DataFrame(rows).reset_index(drop=True)


def select_new_rows(df: pd.DataFrame, ticker: str, run_label: str, seeds: list[int]) -> pd.DataFrame:
    subset = df[(df["ticker"].str.upper() == ticker.upper()) & (df["run_label"] == run_label)]
    rows = []
    for seed in seeds:
        seed_rows = subset[subset["seed"] == seed]
        if seed_rows.empty:
            continue
        rows.append(seed_rows.iloc[-1])
    return pd.DataFrame(rows).reset_index(drop=True)


def compute_seed_deltas(baseline_df: pd.DataFrame, new_df: pd.DataFrame, metrics: list[str] = METRICS) -> pd.DataFrame:
    columns = ["seed"] + [f"{m}_baseline" for m in metrics] + [f"{m}_new" for m in metrics] + [f"{m}_delta" for m in metrics]
    if baseline_df.empty or new_df.empty:
        return pd.DataFrame(columns=columns)

    merged = baseline_df[["seed", *metrics]].merge(new_df[["seed", *metrics]], on="seed", suffixes=("_baseline", "_new"))
    for m in metrics:
        merged[f"{m}_delta"] = merged[f"{m}_new"] - merged[f"{m}_baseline"]
    return merged[columns]


def compare_ticker(
    ticker: str,
    ticker_config: dict,
    baseline_df: pd.DataFrame,
    new_df: pd.DataFrame,
    run_label_suffix: str,
) -> dict:
    seeds = ticker_config["active_seeds"]
    run_label = ticker_config["run_label"]
    new_run_label = f"{run_label}{run_label_suffix}"

    baseline_rows = select_baseline_rows(baseline_df, ticker, run_label, seeds)
    new_rows = select_new_rows(new_df, ticker, new_run_label, seeds)
    deltas = compute_seed_deltas(baseline_rows, new_rows)

    return {
        "ticker": ticker.upper(),
        "run_label": run_label,
        "new_run_label": new_run_label,
        "active_seeds": seeds,
        "baseline_seed_count": int(len(baseline_rows)),
        "new_seed_count": int(len(new_rows)),
        "matched_seeds": deltas["seed"].tolist(),
        "deltas": deltas.to_dict(orient="records"),
    }


def compare_all(
    ensemble_config: dict,
    baseline_df: pd.DataFrame,
    new_df: pd.DataFrame,
    tickers: list[str],
    run_label_suffix: str,
) -> list[dict]:
    results = []
    for ticker in tickers:
        ticker_config = ensemble_config.get(ticker.lower())
        if ticker_config is None:
            results.append({"ticker": ticker.upper(), "error": "no entry in ensemble_config.json"})
            continue
        results.append(compare_ticker(ticker, ticker_config, baseline_df, new_df, run_label_suffix))
    return results
