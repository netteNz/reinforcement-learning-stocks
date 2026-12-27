"""CLI entrypoint for isolated, sharded workstation research experiments.

Examples:
    # Fast synthetic smoke test (zero network, < 2s)
    python scripts/run_experiment.py --exp experiments._template.spec --smoke --merge-shards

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
        help="Dotted module path exporting get_spec() -> ExperimentSpec (e.g. experiments._template.spec).",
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
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # Set GPU affinity before importing torch / xgboost / lightgbm.
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    from src.research.runner import merge_shards, run_worker

    exp_dir = _resolve_exp_dir(args.exp)

    if args.merge_shards and not args.smoke and args.num_workers == 1 and args.worker_id == 0:
        # Allow merge-only invocation when shards already exist.
        shards_dir = exp_dir / "shards"
        if list(shards_dir.glob("worker_*.csv")):
            merged = merge_shards(exp_dir)
            print(f"Merged {len(merged)} trial(s) -> {exp_dir / 'leaderboard.csv'}")
            print(merged[["exp_id", "mean_ic", "ic_ir", "net_sharpe", "dsr_multi_trial"]].head(10).to_string(index=False))
            return

    mod = importlib.import_module(args.exp)
    if not hasattr(mod, "get_spec"):
        raise AttributeError(f"Module {args.exp!r} must export get_spec() -> ExperimentSpec")
    spec = mod.get_spec()

    shard_path = run_worker(
        spec,
        exp_dir,
        worker_id=args.worker_id,
        num_workers=args.num_workers,
        smoke=args.smoke,
        unlock_holdout=args.unlock_holdout,
        export_dashboard_dir=args.export_dashboard,
    )
    print(f"Wrote shard -> {shard_path}")

    if args.merge_shards:
        merged = merge_shards(exp_dir)
        print(f"Merged {len(merged)} trial(s) -> {exp_dir / 'leaderboard.csv'}")
        print(merged[["exp_id", "mean_ic", "ic_ir", "net_sharpe", "dsr_multi_trial"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
