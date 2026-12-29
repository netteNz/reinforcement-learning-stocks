"""CLI for edgar_diff_v2: universe -> fetch -> score -> sweep (dev data only, CPU only).

    python experiments/edgar_diff_v2/run_sweep.py --stage universe   # then commit universe.csv
    python experiments/edgar_diff_v2/run_sweep.py --stage fetch
    python experiments/edgar_diff_v2/run_sweep.py --stage score
    python experiments/edgar_diff_v2/run_sweep.py --stage sweep

Test runs: add --tickers AAPL,DGX,RPM --artifacts-dir <directory outside the repo>.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rich import box  # noqa: E402
from rich.console import Console  # noqa: E402
from rich.table import Table  # noqa: E402

from experiments.edgar_diff_v1.fetch_data import (  # noqa: E402
    RateLimiter,
    _atomic_write_parquet,
    fetch_company_tickers,
)
from experiments.edgar_diff_v1.universe import SECTOR_MAP  # noqa: E402
from experiments.edgar_diff_v2 import fetch_data as fd  # noqa: E402
from experiments.edgar_diff_v2.scorers import MIN_PEERS, run_scoring  # noqa: E402
from experiments.edgar_diff_v2.spec import (  # noqa: E402
    PANEL_FILE,
    PRIMARY_TRIAL,
    SAME_SESSION_PANEL_FILE,
    EdgarDiffV2Spec,
    assemble_panel,
    assert_exclusions_committed,
    assert_preregistered,
)
from experiments.edgar_diff_v2.universe import TARGET_SIZE, run_universe  # noqa: E402
from src.research.contract import ExperimentConfig  # noqa: E402
from src.research.progress import sweep_progress  # noqa: E402
from src.research.runner import evaluate_config, merge_shards, run_worker  # noqa: E402
from src.research.validation import deflated_sharpe_ratio, long_short_bucket_metrics  # noqa: E402

N_TRIALS_TOTAL = 9  # Every EDGAR trial so far: 6 in v1 plus 3 here.
NW_LAGS = 21
COST_STRESS_SPREADS = {7: 5.0, 22: 20.0}  # total bps per side -> spread_bps (fee stays 2)
SCORES_FILE = "scores.parquet"
STATS_FILE = "score_stats.json"
SCORE_OUTPUTS = (SCORES_FILE, STATS_FILE, PANEL_FILE, SAME_SESSION_PANEL_FILE)
ROBUSTNESS_FILE = "robustness.csv"
DECISIONS = {
    "ASK_HOLDOUT": "All holdout gates pass: ask the user about a one-time holdout test.",
    "PLAN_4C": "Signal is present but below the holdout gates: 4C is worth planning.",
    "CLOSE": "Close the EDGAR track and skip 4C.",
}


@dataclass(frozen=True)
class RunContext:
    artifacts_dir: Path
    out_dir: Path  # Where leaderboard, shards and robustness go.
    tickers: tuple[str, ...]
    min_peers: int
    workers: int

    @property
    def test_run(self) -> bool:
        return bool(self.tickers)

    @property
    def excluded_path(self) -> Path:
        return (self.artifacts_dir if self.test_run else fd.EXP_DIR) / "excluded_filings.csv"

    @property
    def leaderboard_name(self) -> str:
        # A test run never writes a file named leaderboard.csv.
        return "test_leaderboard.csv" if self.test_run else "leaderboard.csv"

    def spec(self, panel_file: str = PANEL_FILE) -> EdgarDiffV2Spec:
        return EdgarDiffV2Spec(self.artifacts_dir, require_prereg=not self.test_run, panel_file=panel_file)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run edgar_diff_v2.")
    parser.add_argument("--stage", choices=("universe", "fetch", "score", "sweep", "all"), required=True)
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--tickers", default=None, help="Test runs only: comma-separated tickers.")
    parser.add_argument("--min-peers", type=int, default=None, help="Test runs only: percentile peer floor.")
    parser.add_argument("--workers", type=int, default=None, help=f"Process pool size (max {fd.MAX_WORKERS}).")
    return parser


def make_context(args: argparse.Namespace) -> RunContext:
    tickers = tuple(t.strip().upper() for t in (args.tickers or "").split(",") if t.strip())
    if args.tickers is not None and not tickers:
        raise ValueError("--tickers is empty")
    if args.min_peers is not None and not tickers:
        raise ValueError("--min-peers is test-only; the real run always uses 30 peers")
    if tickers:
        if args.stage == "universe":
            raise ValueError("--tickers cannot be used with --stage universe")
        if args.artifacts_dir is None:
            raise ValueError("--tickers needs --artifacts-dir outside the repository")
        if args.artifacts_dir.resolve().is_relative_to(ROOT_DIR.resolve()):
            raise ValueError("--tickers runs must not write inside the repository")
    artifacts = (args.artifacts_dir or fd.ARTIFACTS_DIR).resolve()
    workers = args.workers or fd.default_workers()
    if not 1 <= workers <= fd.MAX_WORKERS:
        raise ValueError(f"--workers must be in [1, {fd.MAX_WORKERS}]")
    return RunContext(
        artifacts_dir=artifacts,
        out_dir=artifacts if tickers else fd.EXP_DIR,
        tickers=tickers,
        min_peers=MIN_PEERS if args.min_peers is None else args.min_peers,
        workers=workers,
    )


def _check_exclusions_committed(ctx: RunContext) -> None:
    if not ctx.test_run:
        assert_exclusions_committed()


def _check_exclusions_applied(ctx: RunContext, filings: pd.DataFrame) -> None:
    """The fetched data (and any panel built from it) must use the current exclusion list."""
    excluded = set(fd.load_excluded(ctx.excluded_path)) & set(filings["accession"])
    if excluded != set(filings.loc[filings["excluded"], "accession"]):
        raise fd.FetchError("excluded_filings.csv changed since the fetch; rerun --stage fetch and score")


def load_companies(ctx: RunContext) -> pd.DataFrame:
    """symbol, cik, sector: from universe.csv, or from SEC's ticker map in a test run."""
    if ctx.test_run:
        ctx.artifacts_dir.mkdir(parents=True, exist_ok=True)
        with fd.make_client() as client:
            mapping = fetch_company_tickers(client, RateLimiter(min_interval=0.14), ctx.artifacts_dir)
        missing = [t for t in ctx.tickers if t not in mapping]
        if missing:
            raise ValueError(f"No CIK for: {', '.join(missing)}")
        return pd.DataFrame(
            [{"symbol": t, "cik": mapping[t], "sector": SECTOR_MAP.get(t, "Other")} for t in ctx.tickers]
        )
    path = fd.EXP_DIR / "universe.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run --stage universe first")
    universe = pd.read_csv(path, keep_default_na=False)  # "NA" is a valid ticker.
    if len(universe) != TARGET_SIZE or universe["symbol"].duplicated().any():
        raise ValueError(f"universe.csv must hold {TARGET_SIZE} unique symbols")
    return universe[["symbol", "cik", "sector"]]


def _remove_score_outputs(ctx: RunContext) -> None:
    for name in SCORE_OUTPUTS:
        (ctx.artifacts_dir / name).unlink(missing_ok=True)


def stage_fetch(ctx: RunContext) -> None:
    _check_exclusions_committed(ctx)
    _remove_score_outputs(ctx)  # A failed refetch must not leave an older panel to sweep.
    fd.run_fetch(load_companies(ctx), ctx.artifacts_dir, ctx.excluded_path, ctx.workers)


def stage_score(ctx: RunContext) -> None:
    _check_exclusions_committed(ctx)
    art = ctx.artifacts_dir
    filings_path = art / fd.FILINGS_FILE
    # Remove outputs first so a failure here cannot leave an older panel for the sweep.
    _remove_score_outputs(ctx)
    if (art / fd.FAILURES_FILE).exists() or not filings_path.exists():
        raise fd.FetchError("Fetch has not completed cleanly; run --stage fetch and resolve failures first")

    filings = pd.read_parquet(filings_path)
    expected = set(load_companies(ctx)["symbol"])
    if set(filings["symbol"]) != expected:
        raise fd.FetchError("Fetched symbols do not match this run's companies; rerun --stage fetch")
    _check_exclusions_applied(ctx, filings)

    prices = fd.load_prices(sorted(expected), art)
    trading_dates = pd.DatetimeIndex(sorted(pd.to_datetime(prices["timestamp"], utc=True).unique()))
    scores, stats, timing = run_scoring(
        filings, trading_dates, art, min_peers=ctx.min_peers, workers=ctx.workers
    )
    fd.record_timing(art, timing)
    print(timing.describe())
    _atomic_write_parquet(scores, art / SCORES_FILE)
    fd.write_json(art / STATS_FILE, stats)
    _atomic_write_parquet(assemble_panel(prices, scores), art / PANEL_FILE)
    _atomic_write_parquet(
        assemble_panel(prices, scores, delay_sessions=False), art / SAME_SESSION_PANEL_FILE
    )
    print(f"Score counts: {stats}")


def daily_ic(scored: pd.DataFrame) -> pd.Series:
    """Per-date Spearman IC with the same filters as cross_sectional_rank_ic."""
    values: dict[pd.Timestamp, float] = {}
    for ts, group in scored.groupby("timestamp", sort=True):
        valid = group[["score", "fwd_return"]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(valid) < 3 or valid["score"].nunique() < 2 or valid["fwd_return"].nunique() < 2:
            continue
        values[ts] = float(valid["score"].rank().corr(valid["fwd_return"].rank()))
    index = pd.DatetimeIndex(list(values))  # Stays datetime-like even when empty.
    return pd.Series(list(values.values()), index=index, dtype=np.float64).dropna()


def newey_west_t(series: pd.Series, lags: int = NW_LAGS) -> float:
    """t-stat of the mean with Bartlett-weighted autocovariances (21-day labels overlap)."""
    x = series.to_numpy(dtype=np.float64)
    n = len(x)
    if n < 2:
        return float("nan")
    e = x - x.mean()
    variance = float(e @ e) / n
    for lag in range(1, min(lags, n - 1) + 1):
        variance += 2.0 * (1.0 - lag / (lags + 1.0)) * float(e[lag:] @ e[:-lag]) / n
    if variance <= 0.0:
        return float("nan")
    return float(x.mean() / np.sqrt(variance / n))


def decide(net_sharpe: float, max_drawdown: float, dsr9: float, mean_ic: float, ic_t: float) -> str:
    """Pre-registered decision rule for fulltext_yoy at 12 bp; NaN fails every comparison."""
    if net_sharpe > 1.5 and max_drawdown > -0.35 and dsr9 > 0.95:
        return "ASK_HOLDOUT"
    if mean_ic >= 0.02 and ic_t >= 2.0 and net_sharpe >= 0.5:
        return "PLAN_4C"
    return "CLOSE"


def dsr_for_total_trials(row: pd.Series) -> float:
    return deflated_sharpe_ratio(
        sharpe=float(row["net_sharpe"]) / float(row["periods_per_year"]) ** 0.5,
        n_obs=int(row["n_periods"]),
        n_trials=N_TRIALS_TOTAL,
        skew=float(row["skew"]),
        kurtosis=float(row["kurtosis"]),
    )


def phase_panel(scored: pd.DataFrame, phase: int, step: int) -> pd.DataFrame:
    """Rows on every `step`-th date starting at `phase`; phase 0 is what the runner scores."""
    dates = np.sort(scored["timestamp"].unique())
    return scored.loc[scored["timestamp"].isin(dates[phase::step])]


def _bucket(scored: pd.DataFrame, cfg: ExperimentConfig, ppy: float) -> tuple[dict[str, float], pd.DataFrame]:
    return long_short_bucket_metrics(
        scored,
        target_col="fwd_return",
        top_frac=cfg.top_frac,
        fee_bps=cfg.fee_bps,
        spread_bps=cfg.spread_bps,
        periods_per_year=ppy,
        vol_col=cfg.inverse_vol_col,
        return_weights=True,
    )


def robustness_rows(ctx: RunContext) -> list[dict[str, Any]]:
    """Information-only checks, long format (trial, check, key, value). Never used to select."""
    spec = ctx.spec()
    rows: list[dict[str, Any]] = []

    def add(trial: str, check: str, key: str, value: float) -> None:
        rows.append({"trial": trial, "check": check, "key": key, "value": float(value)})

    configs = spec.default_configs()
    sectors = pd.read_parquet(ctx.artifacts_dir / PANEL_FILE, columns=["symbol", "sector"])
    sector_of = sectors.drop_duplicates("symbol").set_index("symbol")["sector"]

    with sweep_progress("robustness", len(configs)) as progress:
        for cfg in configs:
            trial = str(cfg.params["name"])
            progress.update(status=trial)
            main_row, scored = evaluate_config(spec, cfg)
            ppy = main_row["periods_per_year"]

            for total_bps, spread in COST_STRESS_SPREADS.items():
                stressed, _ = evaluate_config(spec, dataclasses.replace(cfg, spread_bps=spread))
                add(trial, f"cost_{total_bps}bp", "net_sharpe", stressed["net_sharpe"])
                add(trial, f"cost_{total_bps}bp", "max_drawdown", stressed["max_drawdown"])

            same, _ = evaluate_config(ctx.spec(SAME_SESSION_PANEL_FILE), cfg)
            for key in ("net_sharpe", "max_drawdown", "mean_ic"):
                add(trial, "same_session", key, same[key])

            for phase in range(cfg.rebalance_step):
                metrics, _ = _bucket(phase_panel(scored, phase, cfg.rebalance_step), cfg, ppy)
                add(trial, "phase_net_sharpe", f"{phase:02d}", metrics["net_sharpe"])

            ic = daily_ic(scored)
            add(trial, "ic_t_newey_west", "t_stat", newey_west_t(ic))
            for year, values in ic.groupby(ic.index.year):
                add(trial, "yearly_ic", str(year), values.mean())

            _, weights = _bucket(phase_panel(scored, 0, cfg.rebalance_step), cfg, ppy)
            if weights.empty:
                progress.advance()
                continue
            returns = weights.dropna(subset=["port_net_ret"]).drop_duplicates("timestamp")
            for year, values in returns.groupby(returns["timestamp"].dt.year)["port_net_ret"]:
                add(trial, "yearly_net_return", str(year), float(np.prod(1.0 + values) - 1.0))
            weights["sector"] = weights["symbol"].map(sector_of).fillna("Other")
            weights["gross"] = weights["target_weight"].abs()
            exposure = weights.groupby(["timestamp", "sector"])[["target_weight", "gross"]].sum()
            n_dates = weights["timestamp"].nunique()
            for sector, values in exposure.groupby(level="sector").sum().iterrows():
                add(trial, "sector_net_weight_mean", str(sector), values["target_weight"] / n_dates)
                add(trial, "sector_gross_weight_mean", str(sector), values["gross"] / n_dates)
            progress.advance()
    return rows


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def render_results(board: pd.DataFrame, t_stats: dict[str, float], test_run: bool) -> None:
    title = "edgar_diff_v2 results" + (" (TEST RUN, not evidence)" if test_run else "")
    table = Table(title=title, box=box.ASCII2)
    for column in ("Trial", "Mean IC", "IC t", "Net SR", "Max DD", "Turnover", f"DSR({N_TRIALS_TOTAL})", "Periods"):
        table.add_column(column, no_wrap=True, justify="left" if column == "Trial" else "right")
    for _, row in board.iterrows():
        trial = json.loads(row["params_json"])["name"]
        table.add_row(
            trial,
            f"{row['mean_ic']:+.4f}",
            f"{t_stats.get(trial, float('nan')):+.2f}",
            f"{row['net_sharpe']:+.3f}",
            f"{row['max_drawdown']:.1%}",
            f"{row['avg_turnover']:.3f}",
            f"{row['dsr_9']:.4f}",
            f"{int(row['n_periods'])}",
        )
    console = Console()
    if console.width < 100:  # Piped output defaults to 80 columns, which truncates the numbers.
        console = Console(width=100)
    console.print(table)


def gpu_memory() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return "unavailable"
    return ", ".join(out.stdout.split("\n")).strip(", ")


def stage_sweep(ctx: RunContext) -> str:
    if not ctx.test_run:
        assert_preregistered()
    _check_exclusions_applied(ctx, pd.read_parquet(ctx.artifacts_dir / fd.FILINGS_FILE))
    before = gpu_memory()
    spec = ctx.spec()
    if not ctx.test_run:
        panel_symbols = set(pd.read_parquet(ctx.artifacts_dir / PANEL_FILE, columns=["symbol"])["symbol"])
        if panel_symbols != set(load_companies(ctx)["symbol"]):
            raise ValueError("Panel symbols do not match universe.csv; rerun fetch and score")

    # merge_shards reads every worker_*.csv, so stale shards would be counted.
    for stale in (ctx.out_dir / "shards").glob("worker_*.csv"):
        stale.unlink()
    (ctx.out_dir / ctx.leaderboard_name).unlink(missing_ok=True)
    run_worker(spec, ctx.out_dir, smoke=False, unlock_holdout=False)

    # merge_shards' DSR counts only 3 trials, so its file is kept out of the report path.
    raw_name = "merged_3trial_dsr_do_not_report.csv"
    raw_path = ctx.artifacts_dir / raw_name
    board = merge_shards(ctx.out_dir, out_filename=str(raw_path))
    board["dsr_9"] = board.apply(dsr_for_total_trials, axis=1)
    board["n_trials_merged"] = N_TRIALS_TOTAL
    board["dsr_multi_trial"] = board["dsr_9"]  # So --view-only also shows the 9-trial value.
    raw_path.unlink(missing_ok=True)
    _write_csv(board, ctx.out_dir / ctx.leaderboard_name)

    robustness = pd.DataFrame(robustness_rows(ctx))
    _write_csv(robustness, ctx.out_dir / ROBUSTNESS_FILE)
    t_rows = robustness.loc[robustness["check"] == "ic_t_newey_west"]
    t_stats = dict(zip(t_rows["trial"], t_rows["value"]))
    render_results(board, t_stats, ctx.test_run)

    primary = board.loc[[json.loads(p)["name"] == PRIMARY_TRIAL for p in board["params_json"]]].iloc[0]
    outcome = decide(
        primary["net_sharpe"], primary["max_drawdown"], primary["dsr_9"],
        primary["mean_ic"], t_stats.get(PRIMARY_TRIAL, float("nan")),
    )
    prefix = "TEST RUN (not a result) " if ctx.test_run else ""
    print(f"{prefix}Decision ({PRIMARY_TRIAL}, 12 bp): {outcome} - {DECISIONS[outcome]}")
    print("Any pass is provisional: the universe has survivorship bias.")
    stats_path = ctx.artifacts_dir / STATS_FILE
    if stats_path.exists():
        print(f"Score counts: {json.loads(stats_path.read_text(encoding='utf-8'))}")
    print(f"GPU memory used before: {before} | after: {gpu_memory()}")
    print(f"Wrote {ctx.out_dir / ctx.leaderboard_name} and {ctx.out_dir / ROBUSTNESS_FILE}")
    return outcome


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        ctx = make_context(args)
        if args.stage == "universe":
            run_universe(ctx.artifacts_dir, fd.EXP_DIR)
            return 0
        if args.stage == "all" and not ctx.test_run:
            if not (fd.EXP_DIR / "universe.csv").exists():
                run_universe(ctx.artifacts_dir, fd.EXP_DIR)
            assert_preregistered()  # A freshly drawn universe must be committed before going on.
        if args.stage in ("fetch", "all"):
            stage_fetch(ctx)
        if args.stage in ("score", "all"):
            stage_score(ctx)
        if args.stage in ("sweep", "all"):
            stage_sweep(ctx)
    except (fd.FetchError, FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
