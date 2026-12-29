"""CLI entrypoint for isolated, sharded workstation research experiments.

Examples:
    # Fast synthetic smoke test (zero network, < 2s)
    python scripts/run_experiment.py --exp experiments._template.spec --smoke --merge-shards

    # Shorthand: --exp crypto_carry_v2 -> experiments.crypto_carry_v2.spec
    python scripts/run_experiment.py --exp crypto_carry_v2 --view-only

    # Dual-GPU / multi-worker sharding (no shared CSV race)
    python scripts/run_experiment.py --exp experiments.crypto_carry_v1.spec --worker-id 0 --num-workers 2 --gpu 0
    python scripts/run_experiment.py --exp experiments.crypto_carry_v1.spec --worker-id 1 --num-workers 2 --gpu 1
    python scripts/run_experiment.py --exp experiments.crypto_carry_v1.spec --merge-shards
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _normalize_exp_module(raw: str) -> str:
    cleaned = raw.strip()
    if "." not in cleaned:
        return f"experiments.{cleaned}.spec"
    return cleaned


def _resolve_exp_dir(module_path: str) -> Path:
    parts = module_path.split(".")
    if len(parts) < 2:
        raise ValueError(f"--exp must be a dotted module path like experiments._template.spec, got {module_path!r}")
    return (ROOT_DIR / Path(*parts[:-1])).resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run an isolated research experiment shard.")
    parser.add_argument(
        "--exp",
        required=True,
        help="Experiment shorthand (e.g. crypto_carry_v2) or dotted module path (e.g. experiments._template.spec).",
    )
    parser.add_argument(
        "--view-only",
        action="store_true",
        help="Display an existing leaderboard.csv with Rich without running workers or merging shards.",
    )
    parser.add_argument("--worker-id", type=int, default=0, help="0-indexed worker shard ID.")
    parser.add_argument("--num-workers", type=int, default=1, help="Total number of parallel workers.")
    parser.add_argument("--gpu", default=None, help="Optional CUDA_VISIBLE_DEVICES value (set before ML imports).")
    parser.add_argument("--smoke", action="store_true", help="Run tiny fast config to verify wiring.")
    parser.add_argument(
        "--unlock-holdout",
        action="store_true",
        help="Evaluate once on locked rows >= holdout_start. Keep OFF during exploration.",
    )
    parser.add_argument(
        "--merge-shards",
        action="store_true",
        help="Merge shards/worker_*.csv into leaderboard.csv and compute multi-trial DSR.",
    )
    parser.add_argument(
        "--export-dashboard",
        type=Path,
        default=None,
        help="Optional directory to write v2 <symbol>_signals.json and rankings_<exp_id>.json.",
    )
    parser.add_argument(
        "--export-trial",
        default=None,
        help="Optional trial name from config.params['name'] to export to dashboard.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # Set GPU affinity before importing torch / xgboost / lightgbm.
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    import pandas as pd

    from src.research.display import render_leaderboard
    from src.research.runner import merge_shards, run_worker

    exp_module = _normalize_exp_module(args.exp)
    exp_dir = _resolve_exp_dir(exp_module)

    if args.view_only:
        lb_path = exp_dir / "leaderboard.csv"
        if not lb_path.exists():
            raise FileNotFoundError(f"No leaderboard found at {lb_path}")
        render_leaderboard(pd.read_csv(lb_path))
        return

    mod = importlib.import_module(exp_module)
    if not hasattr(mod, "get_spec"):
        raise AttributeError(f"Module {exp_module!r} must export get_spec() -> ExperimentSpec")
    spec = mod.get_spec()

    merge_script = getattr(spec, "merge_script", None)
    if args.merge_shards and merge_script:
        parser.error(f"{exp_module} writes its leaderboard only through {merge_script}")

    if (
        args.merge_shards
        and not args.smoke
        and not args.unlock_holdout
        and args.export_dashboard is None
        and args.num_workers == 1
        and args.worker_id == 0
    ):
        # Allow merge-only invocation when shards already exist.
        shards_dir = exp_dir / "shards"
        if list(shards_dir.glob("worker_*.csv")):
            merged = merge_shards(exp_dir)
            print(f"Merged {len(merged)} trial(s) -> {exp_dir / 'leaderboard.csv'}")
            render_leaderboard(merged)
            return

    shard_path = run_worker(
        spec,
        exp_dir,
        worker_id=args.worker_id,
        num_workers=args.num_workers,
        smoke=args.smoke,
        unlock_holdout=args.unlock_holdout,
        export_dashboard_dir=args.export_dashboard,
        export_trial=args.export_trial,
    )
    print(f"Wrote shard -> {shard_path}")

    if args.merge_shards:
        merged = merge_shards(exp_dir)
        print(f"Merged {len(merged)} trial(s) -> {exp_dir / 'leaderboard.csv'}")
        render_leaderboard(merged)


if __name__ == "__main__":
    main()
