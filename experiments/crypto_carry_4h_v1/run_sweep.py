"""Score the three crypto_carry_4h_v1 trials and apply the pre-registered decision rule.

    python -m experiments.crypto_carry_4h_v1.run_sweep                  # real data, needs CUDA
    python -m experiments.crypto_carry_4h_v1.run_sweep --shuffle-check  # leak check, prints rank IC only
    python -m experiments.crypto_carry_4h_v1.run_sweep --smoke          # synthetic, temp dir, CPU

Dev data only. Every output comes from one set of out-of-sample scores per trial.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rich import box
from rich.console import Console
from rich.table import Table

from experiments.crypto_carry_4h_v1.fetch_data import FetchError, check_manifest
from experiments.crypto_carry_4h_v1.panel import base_symbol
from experiments.crypto_carry_4h_v1.spec import (
    CONTROL_TRIAL,
    EXP_DIR,
    PRIMARY_TRIAL,
    RIDGE_TRIAL,
    CryptoCarry4hSpec,
    assert_preregistered,
    require_cuda,
)
from experiments.crypto_carry_v1.fetch_data import UNIVERSE_56, binance_to_dashboard_symbol
from experiments.crypto_carry_v2.spec import LONG_BLOCK_COL
from experiments.crypto_carry_v3.spec import HEDGE_SYMBOL
from src.research.contract import REALIZED_RETURN_COL, ExperimentConfig
from src.research.progress import sweep_progress
from src.research.runner import evaluate_config
from src.research.validation import deflated_sharpe_ratio, long_short_bucket_metrics, newey_west_t

N_TRIALS_TOTAL = 36  # 27 in crypto_carry v1-v3, 6 on Hyperliquid, 3 here. A floor.
NW_LAGS = 21
SHUFFLE_REPEATS = 10
SHUFFLE_MAX_SE = 3.0
STRESS_BPS = 10.0  # 2x the 5 bp fee and 5 bp spread.
LEADERBOARD_FILE = "leaderboard.csv"
ROBUSTNESS_FILE = "robustness.csv"
PAIRED_FILE = "paired_test.csv"
ORIGINAL_56 = frozenset(binance_to_dashboard_symbol(s) for s in UNIVERSE_56)


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def gpu_memory() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return "unavailable"
    return ", ".join(out.stdout.split("\n")).strip(", ")


def portfolio(
    scored: pd.DataFrame, cfg: ExperimentConfig, ppy: float
) -> tuple[dict[str, float], pd.DataFrame]:
    """The runner's portfolio rule, also returning weights and daily net returns."""
    return long_short_bucket_metrics(
        scored,
        target_col=REALIZED_RETURN_COL,
        top_frac=cfg.top_frac,
        fee_bps=cfg.fee_bps,
        spread_bps=cfg.spread_bps,
        periods_per_year=ppy,
        vol_col=cfg.inverse_vol_col,
        long_block_col=cfg.long_block_col,
        tranche_days=cfg.tranche_days,
        target_vol_ann=cfg.target_vol_ann,
        vol_target_lag=cfg.vol_target_lag,
        beta_col=cfg.beta_col,
        beta_hedge_symbol=cfg.beta_hedge_symbol,
        beta_hedge_cap=cfg.beta_hedge_cap,
        return_weights=True,
    )


def daily_net(weights: pd.DataFrame) -> pd.Series:
    rows = weights.dropna(subset=["port_net_ret"]).drop_duplicates("timestamp")
    return rows.set_index("timestamp")["port_net_ret"].sort_index()


def outside_universe(scored: pd.DataFrame) -> pd.DataFrame:
    """Coins outside the original 56, plus BTC scored at the day's median so it only hedges."""
    subset = scored.loc[~base_symbol(scored["symbol"]).isin(ORIGINAL_56)]
    hedge = scored.loc[scored["symbol"] == HEDGE_SYMBOL].copy()
    hedge["score"] = hedge["timestamp"].map(subset.groupby("timestamp")["score"].median())
    # In a crash the distress guard can block most coins, and BTC would then reach the long bucket.
    hedge[LONG_BLOCK_COL] = True
    out = pd.concat([subset, hedge], ignore_index=True)
    return out.sort_values(["timestamp", "symbol"], kind="mergesort").reset_index(drop=True)


def assert_hedge_only(weights: pd.DataFrame) -> None:
    """BTC's whole weight must be the hedge overlay, i.e. it was never picked for a bucket."""
    hedge = weights.loc[weights["symbol"] == HEDGE_SYMBOL]
    picked = (hedge["target_weight"] - hedge["btc_hedge_weight"]).abs() > 1e-9
    if picked.any():
        raise RuntimeError(
            f"{HEDGE_SYMBOL} was picked for a bucket on {int(picked.sum())} day(s) of the subset check"
        )


def dsr_total(row: dict[str, Any]) -> float:
    return deflated_sharpe_ratio(
        sharpe=float(row["net_sharpe"]) / float(row["periods_per_year"]) ** 0.5,
        n_obs=int(row["n_periods"]),
        n_trials=N_TRIALS_TOTAL,
        skew=float(row["skew"]),
        kurtosis=float(row["kurtosis"]),
    )


def decision_gates(
    net_sharpe: float,
    max_drawdown: float,
    dsr: float,
    paired_t: float,
    outside_sharpe: float,
    stressed_sharpe: float,
) -> list[tuple[str, str, float, bool]]:
    """(id, rule, value, passed); NaN fails every comparison."""
    return [
        ("1a", "net Sharpe >= 1.5", net_sharpe, net_sharpe >= 1.5),
        ("1b", "max drawdown better than -35%", max_drawdown, max_drawdown > -0.35),
        ("1c", f"DSR({N_TRIALS_TOTAL}) >= 0.95", dsr, dsr >= 0.95),
        ("2", "Newey-West t of (xgb - control) >= 2", paired_t, paired_t >= 2.0),
        ("3", "net Sharpe > 0 outside the original 56", outside_sharpe, outside_sharpe > 0.0),
        ("4", "net Sharpe > 0 at 2x costs", stressed_sharpe, stressed_sharpe > 0.0),
    ]


def evaluate_trials(
    spec: CryptoCarry4hSpec, smoke: bool
) -> dict[str, tuple[ExperimentConfig, dict[str, Any], pd.DataFrame]]:
    configs = spec.default_configs(smoke=smoke)
    results: dict[str, tuple[ExperimentConfig, dict[str, Any], pd.DataFrame]] = {}
    with sweep_progress("trials (folds)", sum(c.n_splits for c in configs)) as progress:
        spec.on_fit = progress.advance
        try:
            for cfg in configs:
                name = str(cfg.params["name"])
                progress.update(status=f"{name}: loading and features")
                row, scored = evaluate_config(spec, cfg, smoke=smoke)
                results[name] = (cfg, row, scored)
        finally:
            spec.on_fit = None
    return results


def robustness(
    results: dict[str, tuple[ExperimentConfig, dict[str, Any], pd.DataFrame]],
) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Long format (trial, check, key, value) and each trial's daily net returns."""
    rows: list[dict[str, Any]] = []
    daily: dict[str, pd.Series] = {}

    def add(trial: str, check: str, key: str, value: float) -> None:
        rows.append({"trial": trial, "check": check, "key": key, "value": float(value)})

    with sweep_progress("robustness", len(results)) as progress:
        for trial, (cfg, row, scored) in results.items():
            progress.update(status=trial)
            ppy = float(row["periods_per_year"])
            _, weights = portfolio(scored, cfg, ppy)
            daily[trial] = daily_net(weights)

            stressed, _ = portfolio(
                scored, dataclasses.replace(cfg, fee_bps=STRESS_BPS, spread_bps=STRESS_BPS), ppy
            )
            outside, outside_weights = portfolio(outside_universe(scored), cfg, ppy)
            assert_hedge_only(outside_weights)
            for check, metrics in (("cost_2x", stressed), ("outside_56", outside)):
                for key in ("net_sharpe", "max_drawdown", "n_periods"):
                    add(trial, check, key, metrics[key])

            for year, values in daily[trial].groupby(daily[trial].index.year):
                std = values.std(ddof=1)
                add(trial, "yearly_net_return", str(year), np.prod(1.0 + values) - 1.0)
                add(trial, "yearly_net_sharpe", str(year),
                    values.mean() / std * math.sqrt(ppy) if std > 1e-12 else 0.0)
            progress.advance()

    scored = results[PRIMARY_TRIAL][2]
    for label, frame in (("all", scored), ("outside_56", scored.loc[~base_symbol(scored["symbol"]).isin(ORIGINAL_56)])):
        for ts, count in frame.groupby("timestamp")["score"].count().items():
            add(label, "coins_per_day", f"{ts:%Y-%m-%d}", count)
    return pd.DataFrame(rows), daily


def paired_returns(daily: dict[str, pd.Series]) -> pd.DataFrame:
    frame = pd.concat(
        {name: daily[name] for name in (PRIMARY_TRIAL, CONTROL_TRIAL, RIDGE_TRIAL)}, axis=1, join="inner"
    )
    frame["xgb_minus_control"] = frame[PRIMARY_TRIAL] - frame[CONTROL_TRIAL]
    frame["xgb_minus_ridge"] = frame[PRIMARY_TRIAL] - frame[RIDGE_TRIAL]
    return frame.rename_axis("date").reset_index()


def _value(table: pd.DataFrame, trial: str, check: str, key: str) -> float:
    match = table.loc[(table["trial"] == trial) & (table["check"] == check) & (table["key"] == key)]
    return float(match["value"].iloc[0])


def render(
    board: pd.DataFrame,
    checks: pd.DataFrame,
    gates: list[tuple[str, str, float, bool]],
    t_stats: dict[str, float],
    test_run: bool,
) -> None:
    console = Console()
    if console.width < 110:  # Piped output defaults to 80 columns, which truncates numbers.
        console = Console(width=110)
    suffix = " (SMOKE: synthetic data, not evidence)" if test_run else ""
    table = Table(title="crypto_carry_4h_v1 results" + suffix, box=box.ASCII2)
    columns = ("Trial", "Mean IC", "Net SR", "Max DD", "Turnover", f"DSR({N_TRIALS_TOTAL})",
               "2x cost SR", "Outside-56 SR", "Days")
    for column in columns:
        table.add_column(column, no_wrap=True, justify="left" if column == "Trial" else "right")
    for row in board.to_dict("records"):
        trial = json.loads(row["params_json"])["name"]
        table.add_row(
            trial,
            f"{row['mean_ic']:+.4f}",
            f"{row['net_sharpe']:+.3f}",
            f"{row['max_drawdown']:.1%}",
            f"{row['avg_turnover']:.3f}",
            f"{row['dsr_multi_trial']:.4f}",
            f"{_value(checks, trial, 'cost_2x', 'net_sharpe'):+.3f}",
            f"{_value(checks, trial, 'outside_56', 'net_sharpe'):+.3f}",
            f"{int(row['n_periods'])}",
        )
    console.print(table)

    coins = checks.loc[(checks["trial"] == "all") & (checks["check"] == "coins_per_day"), "value"]
    console.print(f"Coins scored per day: min {coins.min():.0f}, median {coins.median():.0f}, max {coins.max():.0f}")
    console.print(
        f"Paired Newey-West t ({NW_LAGS} lags): xgb - control {t_stats['xgb_minus_control']:+.2f}, "
        f"xgb - ridge {t_stats['xgb_minus_ridge']:+.2f}"
    )
    console.print(f"\nDecision rule for {PRIMARY_TRIAL}:")
    for gate_id, rule, value, passed in gates:
        console.print(f"  [{gate_id}] {'PASS' if passed else 'FAIL'}  {rule}  (got {value:+.4f})", markup=False)
    verdict = "PASS" if all(g[3] for g in gates) else "FAIL"
    console.print(f"Overall: {verdict}" + (" (SMOKE, not a result)" if test_run else ""))
    if verdict == "PASS":
        console.print("Next: propose a Hyperliquid check and a separate shadow paper log. Holdout stays locked.")
    else:
        control = board.loc[[json.loads(p)["name"] == CONTROL_TRIAL for p in board["params_json"]]].iloc[0]
        console.print("Next: close learned ranking for crypto carry. No retuning, no extra seeds or features.")
        console.print(
            f"Descriptive only: control net Sharpe {control['net_sharpe']:+.3f}, "
            f"max DD {control['max_drawdown']:.1%}. The forward test does not change."
        )


def run(spec: CryptoCarry4hSpec, out_dir: Path, *, smoke: bool) -> bool:
    """Evaluate, write the three CSVs and print the verdict; True when every gate passes."""
    results = evaluate_trials(spec, smoke)
    rows = [row for _, row, _ in results.values()]
    for row in rows:
        row["n_trials_merged"] = N_TRIALS_TOTAL
        row["dsr_multi_trial"] = dsr_total(row)
    board = pd.DataFrame(rows).sort_values("net_sharpe", ascending=False).reset_index(drop=True)

    checks, daily = robustness(results)
    paired = paired_returns(daily)
    t_stats = {c: newey_west_t(paired[c], NW_LAGS) for c in ("xgb_minus_control", "xgb_minus_ridge")}
    t_rows = [
        {"trial": PRIMARY_TRIAL, "check": "paired_nw_t", "key": key, "value": value}
        for key, value in t_stats.items()
    ]
    checks = pd.concat([checks, pd.DataFrame(t_rows)], ignore_index=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(board, out_dir / LEADERBOARD_FILE)
    _write_csv(checks, out_dir / ROBUSTNESS_FILE)
    _write_csv(paired, out_dir / PAIRED_FILE)

    primary = results[PRIMARY_TRIAL][1]
    gates = decision_gates(
        primary["net_sharpe"],
        primary["max_drawdown"],
        primary["dsr_multi_trial"],
        t_stats["xgb_minus_control"],
        _value(checks, PRIMARY_TRIAL, "outside_56", "net_sharpe"),
        _value(checks, PRIMARY_TRIAL, "cost_2x", "net_sharpe"),
    )
    render(board, checks, gates, t_stats, smoke)
    print(f"Wrote {LEADERBOARD_FILE}, {ROBUSTNESS_FILE} and {PAIRED_FILE} to {out_dir}")
    return all(g[3] for g in gates)


def shuffle_check(
    spec: CryptoCarry4hSpec, *, smoke: bool, repeats: int = SHUFFLE_REPEATS
) -> dict[str, tuple[float, float, bool]]:
    """{trial: (mean rank IC, standard error, passed)} for labels permuted within day in training.

    One noise-trained model still tilts at random towards features that may have real IC, so a
    single shuffle can land away from zero. Only the mean over several is expected to be zero.
    """
    configs = [c for c in spec.default_configs(smoke=smoke) if c.params["model"] != "fixed_carry"]
    out: dict[str, tuple[float, float, bool]] = {}
    with sweep_progress("shuffle check (folds)", repeats * sum(c.n_splits for c in configs)) as progress:
        spec.on_fit = progress.advance
        try:
            for cfg in configs:
                name = str(cfg.params["name"])
                ics = []
                for seed in range(repeats):
                    progress.update(status=f"{name}: shuffle {seed + 1}/{repeats}")
                    params = {**cfg.params, "shuffle_labels": True, "shuffle_seed": seed}
                    row, _ = evaluate_config(spec, dataclasses.replace(cfg, params=params), smoke=smoke)
                    ics.append(row["mean_ic"])
                mean, se = float(np.mean(ics)), float(np.std(ics, ddof=1) / math.sqrt(repeats))
                out[name] = (mean, se, abs(mean) <= SHUFFLE_MAX_SE * se)
        finally:
            spec.on_fit = None
    for name, (mean, se, passed) in out.items():
        print(f"{'PASS' if passed else 'FAIL'}  {name}: shuffled-label rank IC {mean:+.5f} (SE {se:.5f}, n={repeats})")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run crypto_carry_4h_v1.")
    parser.add_argument("--smoke", action="store_true", help="Synthetic data, CPU, temp dir only.")
    parser.add_argument("--shuffle-check", action="store_true", help="Leak check; prints rank IC only.")
    args = parser.parse_args(argv)
    spec = CryptoCarry4hSpec()
    try:
        if not args.smoke:
            assert_preregistered()
            check_manifest(spec.artifacts_dir)
            require_cuda()
        before = gpu_memory()
        try:
            if args.shuffle_check:
                checks = shuffle_check(spec, smoke=args.smoke)
                return 0 if all(passed for _, _, passed in checks.values()) else 1
            out_dir = Path(tempfile.mkdtemp(prefix="crypto_carry_4h_smoke_")) if args.smoke else EXP_DIR
            run(spec, out_dir, smoke=args.smoke)
        finally:
            gc.collect()
            print(f"GPU memory used before: {before} | after: {gpu_memory()}")
    except (FetchError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
