"""The one daily command: snapshot -> score -> optional sync, stopping at the first failure.

The sync runs only if `CARRY_SYNC_TARGET=host:/abs/path` is set in the environment or `.env`.

Usage:
    python scripts/run_daily_carry.py
    python scripts/run_daily_carry.py --no-sync --out-dir tmp/sig --paper-log tmp/paper.jsonl \
        --delta-cache tmp/delta.parquet --hl-candle-cache tmp/hl.parquet
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

import pandas as pd
from dotenv import dotenv_values

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
DEFAULT_OUT_DIR = ROOT_DIR / "data" / "dashboard_signals"
DEFAULT_PAPER_LOG = ROOT_DIR / "data" / "paper_logs" / "hyperliquid_carry_v1.jsonl"
SYNC_KEY = "CARRY_SYNC_TARGET"

RunStep = Callable[[list[str]], int]


def _run_step(argv: list[str]) -> int:
    sys.stdout.flush()  # keep our lines ahead of the child's
    return subprocess.run(argv, cwd=ROOT_DIR).returncode


def resolve_sync_target(env: Mapping[str, str], env_file: Path) -> str | None:
    """The environment wins over `.env`; only this one key is read."""
    value = env.get(SYNC_KEY)
    if not value and env_file.is_file():
        value = dotenv_values(env_file).get(SYNC_KEY)
    return value.strip() if value and value.strip() else None


def _log_size(path: Path) -> int:
    return path.stat().st_size if path.exists() else 0


def report_book_date(out_dir: Path, logged: bool, now_utc: pd.Timestamp) -> None:
    latest = json.loads((out_dir / "rankings_latest.json").read_text(encoding="utf-8"))
    book = pd.Timestamp(latest["as_of_utc"])
    yesterday = now_utc.floor("D") - pd.Timedelta(days=1)
    status = "new entry logged" if logged else "nothing new logged"
    if book < yesterday:
        print(
            f"\n[NOT PUBLISHED YET] Book date is {book:%Y-%m-%d}, older than yesterday "
            f"({yesterday:%Y-%m-%d}): {status}. Run again later."
        )
    else:
        print(f"\nBook date {book:%Y-%m-%d}: {status}.")


def main(
    argv: list[str] | None = None,
    *,
    run_step: RunStep = _run_step,
    env: Mapping[str, str] | None = None,
    env_file: Path = ROOT_DIR / ".env",
    now_utc: pd.Timestamp | None = None,
) -> int:
    parser = argparse.ArgumentParser(description="Daily carry snapshot, scoring and dashboard sync.")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--paper-log", type=Path, default=None)
    parser.add_argument("--delta-cache", type=Path, default=None)
    parser.add_argument("--hl-candle-cache", type=Path, default=None)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--no-sync", action="store_true")
    group.add_argument("--sync-dry-run", action="store_true")
    args = parser.parse_args(argv)

    # Children run from the repo root, so resolve user paths against the caller's directory first.
    paths = {
        name: getattr(args, name).resolve() if getattr(args, name) is not None else None
        for name in ("out_dir", "paper_log", "delta_cache", "hl_candle_cache")
    }

    def _flags(*names: str) -> list[str]:
        out: list[str] = []
        for name in names:
            if paths[name] is not None:
                out += [f"--{name.replace('_', '-')}", str(paths[name])]
        return out

    out_dir = paths["out_dir"] or DEFAULT_OUT_DIR
    paper_log = paths["paper_log"] or DEFAULT_PAPER_LOG
    size_before = _log_size(paper_log)

    snapshot = [sys.executable, str(SCRIPTS_DIR / "live_carry_snapshot.py")]
    code = run_step(snapshot + _flags("out_dir", "paper_log", "delta_cache", "hl_candle_cache"))
    if code != 0:
        print(f"Snapshot failed (exit {code}); stopping.", file=sys.stderr)
        return code
    report_book_date(
        out_dir, _log_size(paper_log) > size_before, now_utc if now_utc is not None else pd.Timestamp.now(tz="UTC")
    )

    code = run_step(
        [sys.executable, str(SCRIPTS_DIR / "score_paper_log.py")] + _flags("paper_log", "hl_candle_cache")
    )
    if code != 0:
        print(f"Scoring failed (exit {code}); stopping before sync.", file=sys.stderr)
        return code

    if args.no_sync:
        print("\nSync skipped (--no-sync).")
        return 0
    target = resolve_sync_target(os.environ if env is None else env, env_file)
    if target is None:
        print(f"\nSync skipped: {SYNC_KEY} is not set in the environment or .env.")
        return 0
    sync = [
        sys.executable, str(SCRIPTS_DIR / "carry_sync.py"),
        "--target", target, "--local-dir", str(out_dir),
    ]
    code = run_step(sync + (["--dry-run"] if args.sync_dry_run else []))
    if code != 0:
        print(f"Sync failed (exit {code}).", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
