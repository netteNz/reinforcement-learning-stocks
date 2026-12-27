"""
DuckDB-based integrity audit of the cached training-data parquet files in data/.

Runs the same checks market_data.py's _validate_training_data_quality() performs inline on a
single loaded ticker (null/duplicate/out-of-order Date, minimum row count, NaN/inf values), plus
checks that only make sense auditing the whole cache directory at once: the High>=Low invariant,
RawClose positivity, staleness vs. today, missing trading-day gaps, frozen/stuck price runs,
extreme single-bar moves, and RawClose agreement between each ticker's raw and stationary cache
file. All via DuckDB SQL directly against the parquet files, so a corrupted cache is caught even
for a ticker nobody has loaded recently. See src/data_integrity.py for the check definitions.

Usage:
    .venv/Scripts/python.exe scripts/check_data_integrity.py
    .venv/Scripts/python.exe scripts/check_data_integrity.py --output-json reports/data_integrity_check.json --write-report
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.data_integrity import check_all, check_cross_file_consistency  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit data/*.parquet cache files for integrity issues")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory containing parquet caches")
    parser.add_argument("--pattern", type=str, default="tech_training_data*.parquet", help="Glob pattern for cache files")
    parser.add_argument("--output-json", type=str, default="", help="Optional output JSON path (relative to repo root if not absolute)")
    parser.add_argument("--write-report", action="store_true", help="Also write a dated Markdown summary under reports/")
    return parser.parse_args()


def resolve_path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else ROOT_DIR / path


def print_summary(results: list[dict]) -> None:
    status_width = max((len(r["status"]) for r in results), default=6)
    for r in results:
        line = f"[{r['status']:<{status_width}}] {r['file']:<45} rows={r['row_count']:<8} range={r['date_min']}..{r['date_max']}"
        print(line)
        for issue in r["issues"]:
            print(f"    FAIL: {issue}")
        for warning in r["warnings"]:
            print(f"    WARN: {warning}")

    n_fail = sum(1 for r in results if r["status"] == "FAIL")
    n_warn = sum(1 for r in results if r["status"] == "WARN")
    n_pass = len(results) - n_fail - n_warn
    print(f"\n{len(results)} file(s) checked: {n_pass} PASS, {n_warn} WARN, {n_fail} FAIL")


def print_cross_file_summary(results: list[dict]) -> None:
    print("\n--- Cross-file consistency (raw vs stationary RawClose) ---")
    for r in results:
        if r["status"] == "SKIP":
            continue
        line = (
            f"[{r['status']:<4}] {r['ticker']:<10} raw={r['raw_file'] or '-':<40} "
            f"stationary={r['stationary_file'] or '-':<45} overlap={r['overlap_rows']}"
        )
        print(line)
        for issue in r["issues"]:
            print(f"    FAIL: {issue}")
        for warning in r["warnings"]:
            print(f"    WARN: {warning}")

    checked = [r for r in results if r["status"] != "SKIP"]
    n_fail = sum(1 for r in checked if r["status"] == "FAIL")
    n_warn = sum(1 for r in checked if r["status"] == "WARN")
    n_pass = len(checked) - n_fail - n_warn
    print(f"\n{len(checked)} ticker pair(s) checked: {n_pass} PASS, {n_warn} WARN, {n_fail} FAIL")


def write_markdown_report(results: list[dict], cross_results: list[dict], report_path: Path) -> None:
    n_fail = sum(1 for r in results if r["status"] == "FAIL")
    n_warn = sum(1 for r in results if r["status"] == "WARN")
    n_pass = len(results) - n_fail - n_warn

    lines = [
        f"# Data Integrity Check ({date.today().isoformat()})",
        "",
        f"Checked {len(results)} parquet cache file(s) under `data/` via `scripts/check_data_integrity.py`: "
        f"{n_pass} PASS, {n_warn} WARN, {n_fail} FAIL.",
        "",
        "| File | Status | Rows | Date range | Issues |",
        "|------|--------|------|------------|--------|",
    ]
    for r in results:
        issues = "; ".join(r["issues"] + r["warnings"]) or "-"
        lines.append(f"| {r['file']} | {r['status']} | {r['row_count']} | {r['date_min']}..{r['date_max']} | {issues} |")

    checked = [r for r in cross_results if r["status"] != "SKIP"]
    cn_fail = sum(1 for r in checked if r["status"] == "FAIL")
    cn_warn = sum(1 for r in checked if r["status"] == "WARN")
    cn_pass = len(checked) - cn_fail - cn_warn

    lines += [
        "",
        f"## Cross-file consistency ({len(checked)} ticker pair(s): {cn_pass} PASS, {cn_warn} WARN, {cn_fail} FAIL)",
        "",
        "| Ticker | Raw file | Stationary file | Status | Overlap rows | Notes |",
        "|--------|----------|------------------|--------|---------------|-------|",
    ]
    for r in checked:
        notes = "; ".join(r["issues"] + r["warnings"]) or "-"
        lines.append(
            f"| {r['ticker']} | {r['raw_file'] or '-'} | {r['stationary_file'] or '-'} | "
            f"{r['status']} | {r['overlap_rows']} | {notes} |"
        )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nMarkdown report written to {report_path}")


def main() -> int:
    args = parse_args()
    data_dir = resolve_path(args.data_dir)

    results = check_all(data_dir, pattern=args.pattern)
    if not results:
        print(f"No files matched pattern '{args.pattern}' under {data_dir}")
        return 1

    print_summary(results)

    cross_results = check_cross_file_consistency(data_dir, pattern=args.pattern)
    print_cross_file_summary(cross_results)

    if args.output_json:
        out_path = resolve_path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"files": results, "cross_file_consistency": cross_results}, indent=2),
            encoding="utf-8",
        )
        print(f"\nJSON results written to {out_path}")

    if args.write_report:
        report_path = ROOT_DIR / "reports" / f"data_integrity_check_{date.today().isoformat()}.md"
        write_markdown_report(results, cross_results, report_path)

    any_fail = any(r["status"] == "FAIL" for r in results) or any(r["status"] == "FAIL" for r in cross_results)
    return 1 if any_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
