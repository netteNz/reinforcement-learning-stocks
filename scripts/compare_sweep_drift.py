"""
Compare a refreshed-data experiment sweep against the current production baseline to detect
behavioral drift caused by newer market data.

Reads active_seeds/run_label per ticker from staging/models/ensemble_config.json (the canonical
production config -- see CLAUDE.md), pulls the baseline champion row per seed from the historical
leaderboard, pulls the new sweep's row per seed from the refresh-audit leaderboard, and reports
per-seed and mean deltas on test_sharpe_ratio, test_alpha_vs_qqq, test_actionable_accuracy,
test_trade_win_rate, test_trade_rate. See src/sweep_drift.py for the comparison logic, including
why baseline row selection filters out collapsed re-runs.

Does not re-implement gate pass/fail logic -- run scripts/evaluate_sweep.py against the new
leaderboard file separately for gate status on the fresh-data run.

Usage:
    .venv/Scripts/python.exe scripts/compare_sweep_drift.py
    .venv/Scripts/python.exe scripts/compare_sweep_drift.py --run-label-suffix -refresh-0807 --write-report
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.sweep_drift import METRICS, compare_all, load_ensemble_config  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare a refreshed-data sweep against the production baseline")
    parser.add_argument("--ensemble-config", type=str, default="staging/models/ensemble_config.json")
    parser.add_argument("--baseline-csv", type=str, default="data/experiment_leaderboard_history.csv")
    parser.add_argument("--new-csv", type=str, default="data/experiment_leaderboard_refresh_audit.csv")
    parser.add_argument("--tickers", type=str, default="nvda,amd,mu")
    parser.add_argument("--run-label-suffix", type=str, default="-refresh-0807")
    parser.add_argument("--output-json", type=str, default="")
    parser.add_argument("--write-report", action="store_true")
    return parser.parse_args()


def resolve_path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else ROOT_DIR / path


def print_summary(results: list[dict]) -> None:
    for r in results:
        if "error" in r:
            print(f"[{r['ticker']}] {r['error']}")
            continue

        print(f"\n=== {r['ticker']} ({r['run_label']} -> {r['new_run_label']}) ===")
        print(f"baseline seeds matched: {r['baseline_seed_count']}/{len(r['active_seeds'])}, new seeds matched: {r['new_seed_count']}/{len(r['active_seeds'])}")
        if not r["deltas"]:
            print("  no overlapping seeds between baseline and new sweep -- nothing to compare yet.")
            continue
        for row in r["deltas"]:
            print(f"  seed {row['seed']}:")
            for m in METRICS:
                print(f"    {m}: {row[f'{m}_baseline']:.4f} -> {row[f'{m}_new']:.4f} (delta {row[f'{m}_delta']:+.4f})")


def write_markdown_report(results: list[dict], report_path: Path) -> None:
    lines = [f"# Refresh Sweep Drift Comparison ({date.today().isoformat()})", ""]
    for r in results:
        if "error" in r:
            lines.append(f"## {r['ticker']}: {r['error']}")
            lines.append("")
            continue

        lines.append(f"## {r['ticker']} — `{r['run_label']}` vs `{r['new_run_label']}`")
        lines.append("")
        lines.append(f"Baseline seeds matched: {r['baseline_seed_count']}/{len(r['active_seeds'])}. New seeds matched: {r['new_seed_count']}/{len(r['active_seeds'])}.")
        lines.append("")
        if not r["deltas"]:
            lines.append("No overlapping seeds between baseline and new sweep.")
            lines.append("")
            continue

        header = ["seed"] + [f"{m} (base -> new, delta)" for m in METRICS]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "---|" * len(header))
        for row in r["deltas"]:
            cells = [str(row["seed"])]
            for m in METRICS:
                cells.append(f"{row[f'{m}_baseline']:.4f} -> {row[f'{m}_new']:.4f} ({row[f'{m}_delta']:+.4f})")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nMarkdown report written to {report_path}")


def main() -> int:
    args = parse_args()

    ensemble_config = load_ensemble_config(resolve_path(args.ensemble_config))
    baseline_csv = resolve_path(args.baseline_csv)
    new_csv = resolve_path(args.new_csv)

    if not new_csv.exists():
        print(f"New sweep leaderboard not found at {new_csv} -- run the sweep commands first.")
        return 1

    baseline_df = pd.read_csv(baseline_csv)
    new_df = pd.read_csv(new_csv)
    tickers = [t.strip() for t in args.tickers.split(",") if t.strip()]

    results = compare_all(ensemble_config, baseline_df, new_df, tickers, args.run_label_suffix)
    print_summary(results)

    if args.output_json:
        out_path = resolve_path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nJSON results written to {out_path}")

    if args.write_report:
        report_path = ROOT_DIR / "reports" / f"sweep_drift_comparison_{date.today().isoformat()}.md"
        write_markdown_report(results, report_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
