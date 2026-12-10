"""
Characterize a collapsed (never-trades / always-Hold) seed's policy by replaying it
deterministically over a real split and reporting the action distribution.

Generalizes scripts/diagnose_amd.py (which hardcoded AMD's config and a glob-matched model
path) into a reusable tool: looks up the exact env config and model_path from the leaderboard
row itself (ticker + run_label + seed), so it works for any collapsed run without hand-copying
reward-shaping flags. Loads MaskablePPO if the model file was trained with action masking,
falling back to plain PPO otherwise.

Usage:
    .venv/Scripts/python.exe scripts/diagnose_seed_collapse.py \
        --leaderboard data/experiment_leaderboard_refresh_audit.csv \
        --ticker MU --run-label mu-phase1-baseline-refresh-0807 --seed 3
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.experiments import _split_walk_forward  # noqa: E402
from src.market_data import get_tech_training_data  # noqa: E402
from src.trading_env import TradingEnv  # noqa: E402

ENV_KWARG_COLUMNS = [
    "transaction_cost_rate",
    "trade_penalty",
    "execution_mode",
    "spread_bps",
    "slippage_bps",
    "reward_clip",
    "reward_ignore_transaction_cost",
    "reward_mode",
    "rolling_reward_window",
    "reward_epsilon",
    "reward_pnl_scale",
    "binary_actions",
    "min_hold_bars",
    "use_cooldown_obs",
    "max_weight_delta_per_step",
    "reward_return_scale",
    "reward_direction_scale",
    "reward_hold_penalty_scale",
    "reward_drawdown_penalty_scale",
    "reward_action_bonus_scale",
    "reward_turnover_penalty_scale",
    "realistic_execution",
    "rebalance_band",
    "initial_balance",
]
BOOL_COLUMNS = {"reward_ignore_transaction_cost", "binary_actions", "use_cooldown_obs", "realistic_execution"}
INT_COLUMNS = {"rolling_reward_window", "min_hold_bars"}
FLOAT_COLUMNS = {"rebalance_band", "initial_balance"}
# Columns added after the first leaderboard rows were written. Older rows either lack them
# or (after a concat with newer rows) hold NaN; those runs used the legacy execution path at
# the TradingEnv default balance, so these values reproduce them exactly.
LEGACY_ENV_DEFAULTS = {
    "realistic_execution": False,
    "rebalance_band": 0.05,
    "initial_balance": 1000.0,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay a model deterministically and report its action distribution")
    parser.add_argument("--leaderboard", type=str, required=True)
    parser.add_argument("--ticker", type=str, required=True)
    parser.add_argument("--run-label", type=str, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--max-print-steps", type=int, default=20, help="Print at most this many transition rows")
    return parser.parse_args()


def load_row(leaderboard_path: Path, ticker: str, run_label: str, seed: int) -> pd.Series:
    df = pd.read_csv(leaderboard_path)
    matches = df[(df["ticker"].str.upper() == ticker.upper()) & (df["run_label"] == run_label) & (df["seed"] == seed)]
    if matches.empty:
        raise SystemExit(f"No leaderboard row found for ticker={ticker} run_label={run_label} seed={seed}")
    return matches.iloc[-1]


def build_env_kwargs(row: pd.Series) -> dict:
    kwargs = {}
    for col in ENV_KWARG_COLUMNS:
        if col in LEGACY_ENV_DEFAULTS:
            value = row.get(col, np.nan)
            if pd.isna(value):
                value = LEGACY_ENV_DEFAULTS[col]
        else:
            value = row[col]
        if col in BOOL_COLUMNS:
            value = bool(value)
        elif col in INT_COLUMNS:
            value = int(value)
        elif col in FLOAT_COLUMNS:
            value = float(value)
        elif isinstance(value, (np.floating, np.integer)):
            value = value.item()
        kwargs[col] = value
    return kwargs


def load_model(model_path: Path):
    try:
        from sb3_contrib import MaskablePPO
        return MaskablePPO.load(model_path), True
    except Exception:
        from stable_baselines3 import PPO
        return PPO.load(model_path), False


def main() -> int:
    args = parse_args()
    row = load_row(Path(args.leaderboard), args.ticker, args.run_label, args.seed)

    use_stationary = bool(row["use_stationary_features"])
    df = get_tech_training_data(
        ticker_preset=args.ticker.lower(),
        include_news=bool(row["include_news"]),
        refresh=False,
        use_stationary_features=use_stationary,
    )
    train_df, val_df, test_df = _split_walk_forward(df, train_ratio=args.train_ratio, val_ratio=args.val_ratio)
    split_df = val_df if args.split == "val" else test_df
    print(f"Split sizes -- train={len(train_df)} val={len(val_df)} test={len(test_df)}; using {args.split} ({len(split_df)} rows)")

    env_kwargs = build_env_kwargs(row)
    print(f"Env kwargs: {env_kwargs}")

    model_path = Path(row["model_path"])
    if not model_path.exists():
        raise SystemExit(f"model_path from leaderboard row does not exist locally: {model_path}")
    model, is_maskable = load_model(model_path)
    print(f"Loaded {'MaskablePPO' if is_maskable else 'PPO'} from {model_path}")

    env = TradingEnv(split_df, **env_kwargs)
    obs, _ = env.reset()

    action_counts: Counter = Counter()
    position_changes = 0
    printed = 0
    n_steps = len(split_df) - 1

    print("\n--- Deterministic replay ---")
    for step in range(n_steps):
        if is_maskable:
            action_masks = env.action_masks()
            action, _ = model.predict(obs, action_masks=action_masks, deterministic=True)
        else:
            action, _ = model.predict(obs, deterministic=True)

        pre_pos = env.pm.current_weight
        obs, reward, terminated, truncated, info = env.step(action)
        post_pos = env.pm.current_weight
        changed = pre_pos != post_pos

        action_counts[int(np.asarray(action).flatten()[0])] += 1
        if changed:
            position_changes += 1
            if printed < args.max_print_steps:
                print(f"step {step:4d} | action={action} | pos {pre_pos:.2f} -> {post_pos:.2f} | reward={reward:.5f}")
                printed += 1

        if terminated or truncated:
            break

    print(f"\n--- Summary ({args.split}, {n_steps} steps) ---")
    print(f"Action distribution: {dict(action_counts)}")
    print(f"Position changes (trades): {position_changes} / {n_steps} ({position_changes / max(n_steps, 1):.1%})")
    if position_changes == 0:
        dominant_action = action_counts.most_common(1)[0][0] if action_counts else None
        print(f"COLLAPSED: model took action {dominant_action} on every single step -- never traded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
