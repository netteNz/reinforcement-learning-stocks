"""Copy the Carry Book dashboard files to the TradeView host over ssh/scp.

Only `*-usd_signals.json`, `rankings_hyperliquid_carry_live.json` and `rankings_latest.json` are sent,
and only remote files matching those carry patterns can ever be removed. Stock files are untouched.

Usage:
    python scripts/carry_sync.py --target host:/abs/dir [--dry-run]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_LOCAL_DIR = ROOT_DIR / "data" / "dashboard_signals"

# rankings_latest last: it is what the dashboard reads, so it must only change once the rest is in place.
RANKINGS_FILES = ("rankings_hyperliquid_carry_live.json", "rankings_latest.json")
_SIGNAL_RE = re.compile(r"[a-z0-9]+-usd_signals\.json")
_RANKINGS_RE = re.compile(r"rankings_[A-Za-z0-9_-]+\.json")
_HOST_RE = re.compile(r"[A-Za-z0-9._][A-Za-z0-9._-]*")
_PATH_RE = re.compile(r"/[A-Za-z0-9._/-]+")
_SSH_OPTS = ["-o", "BatchMode=yes"]

# Every remote operation goes through one of these: (argv, cwd) -> stdout, raising on failure.
Runner = Callable[[list[str], "Path | None"], str]


@dataclass(frozen=True)
class Target:
    host: str
    path: str


@dataclass(frozen=True)
class Plan:
    replace: list[str]
    add: list[str]
    remove: list[str]
    untouched: list[str]


def parse_target(text: str) -> Target:
    """Validate `host:/abs/path`. Both parts end up on a command line, so be strict."""
    host, sep, path = text.partition(":")
    path = path.rstrip("/")
    if not sep or not _HOST_RE.fullmatch(host) or not _PATH_RE.fullmatch(path) or ".." in path:
        raise ValueError(f"Invalid sync target {text!r}; expected host:/absolute/path")
    return Target(host, path)


def run_command(argv: list[str], cwd: Path | None = None) -> str:
    proc = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(f"{argv[0]} failed ({proc.returncode}): {proc.stderr.strip()}")
    return proc.stdout


def _is_carry_file(name: str) -> bool:
    return bool(_SIGNAL_RE.fullmatch(name) or _RANKINGS_RE.fullmatch(name))


def collect_local(local_dir: Path) -> list[str]:
    """Return the files to send, signals first and `rankings_latest.json` last.

    Refuses unless the book is eligibility-verified, not production ready and non-empty.
    """
    latest = json.loads((local_dir / "rankings_latest.json").read_text(encoding="utf-8"))
    if (
        latest.get("eligibility_verified") is not True
        or latest.get("production_ready") is not False
        or not latest.get("rankings")
    ):
        raise RuntimeError(
            "Refusing to sync: rankings_latest.json must have eligibility_verified true, "
            "production_ready false and at least one row"
        )
    for name in RANKINGS_FILES:
        if not (local_dir / name).is_file():
            raise RuntimeError(f"Refusing to sync: {name} is missing")
    signals = sorted(p.name for p in local_dir.glob("*-usd_signals.json") if p.is_file())
    bad = [n for n in signals if not _SIGNAL_RE.fullmatch(n)]
    if bad:
        raise RuntimeError(f"Refusing to sync: unexpected signal file name(s) {bad}")
    absent = sorted(
        {f"{str(r['symbol']).lower()}_signals.json" for r in latest["rankings"]} - set(signals)
    )
    if absent:
        raise RuntimeError(f"Refusing to sync: ranked coins without a signal file: {', '.join(absent)}")
    return signals + list(RANKINGS_FILES)


def _ssh(target: Target, command: str, runner: Runner) -> str:
    return runner(["ssh", *_SSH_OPTS, target.host, command], None)


def plan_sync(target: Target, local_names: list[str], runner: Runner) -> Plan:
    remote = set(_ssh(target, f"ls -1 -- {shlex.quote(target.path)}", runner).split("\n"))
    remote = {n.strip() for n in remote if n.strip()}
    local = set(local_names)
    stale = {n for n in remote - local if _is_carry_file(n)}
    return Plan(
        replace=sorted(local & remote),
        add=sorted(local - remote),
        remove=sorted(stale),
        untouched=sorted(remote - local - stale),
    )


def sync(target: Target, local_dir: Path, runner: Runner = run_command, *, dry_run: bool = False) -> Plan:
    names = collect_local(local_dir)
    plan = plan_sync(target, names, runner)
    if dry_run:
        return plan

    token = uuid.uuid4().hex[:8]
    temps = {name: f".carry_sync_{token}_{name}" for name in names}
    cd = f"cd {shlex.quote(target.path)}"
    cleanup = f"{cd} && rm -f -- " + " ".join(temps.values())
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        digests: dict[str, str] = {}
        for name, temp in temps.items():
            shutil.copyfile(local_dir / name, stage / temp)
            digests[temp] = hashlib.sha256((stage / temp).read_bytes()).hexdigest()
        try:
            # Relative source names keep a Windows drive letter from looking like a remote host.
            runner(
                ["scp", "-q", *_SSH_OPTS, *[f"./{t}" for t in temps.values()], f"{target.host}:{target.path}/"],
                stage,
            )
            out = _ssh(target, f"{cd} && sha256sum -- " + " ".join(temps.values()), runner)
            remote = {
                parts[1].lstrip("*"): parts[0]
                for parts in (line.split() for line in out.splitlines())
                if len(parts) == 2
            }
            bad = sorted(t for t, digest in digests.items() if remote.get(t) != digest)
            if bad:
                raise RuntimeError(f"Upload verification failed for {len(bad)} file(s): {', '.join(bad)}")
            # One command, in order, stopping at the first failure.
            moves = " && ".join(f"mv -f -- {temp} {name}" for name, temp in temps.items())
            _ssh(target, f"{cd} && {moves}", runner)
        except Exception:
            try:
                _ssh(target, cleanup, runner)
            except Exception as exc:  # keep the original error
                print(f"Warning: could not remove temp files on {target.host}: {exc}", file=sys.stderr)
            raise
    if plan.remove:
        _ssh(target, f"{cd} && rm -f -- " + " ".join(plan.remove), runner)
    return plan


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Sync the Carry Book files to the dashboard host.")
    parser.add_argument("--target", required=True, help="host:/absolute/path")
    parser.add_argument("--local-dir", type=Path, default=DEFAULT_LOCAL_DIR)
    parser.add_argument("--dry-run", action="store_true", help="List the changes; change nothing.")
    args = parser.parse_args(argv)
    target = parse_target(args.target)
    plan = sync(target, args.local_dir, dry_run=args.dry_run)
    print(f"\n=== Carry Book sync{' (dry run, nothing changed)' if args.dry_run else ''} ===")
    for label, files in (
        ("replace", plan.replace),
        ("add", plan.add),
        ("remove", plan.remove),
        ("untouched", plan.untouched),
    ):
        print(f"{label} ({len(files)}): {', '.join(files) if files else '-'}")


if __name__ == "__main__":
    main()
