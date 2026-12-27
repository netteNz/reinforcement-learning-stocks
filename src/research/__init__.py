"""Isolated, anti-overfit research harness and v2 dashboard signal contract."""

from src.research.contract import (
    ExperimentConfig,
    ExperimentSpec,
    build_signal_export_v2,
    write_rankings_export,
    write_signal_export_v2,
)
from src.research.display import render_leaderboard
from src.research.runner import (
    evaluate_config,
    merge_shards,
    run_worker,
    shard_configs,
)
from src.research.validation import (
    cross_sectional_rank_ic,
    deflated_sharpe_ratio,
    enforce_holdout_vault,
    long_short_bucket_metrics,
    purged_walk_forward_splits,
)

__all__ = [
    "ExperimentConfig",
    "ExperimentSpec",
    "build_signal_export_v2",
    "cross_sectional_rank_ic",
    "deflated_sharpe_ratio",
    "enforce_holdout_vault",
    "evaluate_config",
    "long_short_bucket_metrics",
    "merge_shards",
    "purged_walk_forward_splits",
    "render_leaderboard",
    "run_worker",
    "shard_configs",
    "write_rankings_export",
    "write_signal_export_v2",
]
