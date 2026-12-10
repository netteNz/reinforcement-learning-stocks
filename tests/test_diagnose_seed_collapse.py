import sys
from pathlib import Path

import pandas as pd
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import diagnose_seed_collapse  # noqa: E402


def _row_dict(**overrides) -> dict:
    base = {
        "ticker": "MU",
        "run_label": "mu-phase1-baseline-refresh-0807",
        "seed": 3,
        "transaction_cost_rate": 0.001,
        "trade_penalty": 0.05,
        "execution_mode": "same_bar",
        "spread_bps": 0.0,
        "slippage_bps": 0.0,
        "reward_clip": 1.0,
        "reward_ignore_transaction_cost": 0,
        "reward_mode": "sharpe",
        "rolling_reward_window": 100,
        "reward_epsilon": 1e-06,
        "reward_pnl_scale": 0.0,
        "binary_actions": 1,
        "min_hold_bars": 1,
        "use_cooldown_obs": 0,
        "max_weight_delta_per_step": 0.0,
        "reward_return_scale": 1.0,
        "reward_direction_scale": 0.35,
        "reward_hold_penalty_scale": 0.1,
        "reward_drawdown_penalty_scale": 0.1,
        "reward_action_bonus_scale": 0.02,
        "reward_turnover_penalty_scale": 0.05,
        "use_stationary_features": 1,
        "include_news": 0,
        "model_path": "/some/path/model.zip",
    }
    base.update(overrides)
    return base


def test_load_row_finds_exact_match(tmp_path) -> None:
    df = pd.DataFrame([_row_dict(), _row_dict(seed=7)])
    csv_path = tmp_path / "leaderboard.csv"
    df.to_csv(csv_path, index=False)

    row = diagnose_seed_collapse.load_row(csv_path, "mu", "mu-phase1-baseline-refresh-0807", 3)

    assert row["seed"] == 3


def test_load_row_raises_when_no_match(tmp_path) -> None:
    df = pd.DataFrame([_row_dict()])
    csv_path = tmp_path / "leaderboard.csv"
    df.to_csv(csv_path, index=False)

    with pytest.raises(SystemExit):
        diagnose_seed_collapse.load_row(csv_path, "mu", "mu-phase1-baseline-refresh-0807", 999)


def test_build_env_kwargs_casts_bools_and_ints() -> None:
    df = pd.DataFrame([_row_dict()])
    row = df.iloc[0]

    kwargs = diagnose_seed_collapse.build_env_kwargs(row)

    assert kwargs["binary_actions"] is True
    assert kwargs["use_cooldown_obs"] is False
    assert kwargs["reward_ignore_transaction_cost"] is False
    assert isinstance(kwargs["rolling_reward_window"], int)
    assert isinstance(kwargs["min_hold_bars"], int)
    assert isinstance(kwargs["transaction_cost_rate"], float)


def test_build_env_kwargs_old_row_without_execution_columns_uses_legacy_defaults() -> None:
    """Rows written before realistic_execution/rebalance_band/initial_balance were recorded."""
    row = pd.DataFrame([_row_dict()]).iloc[0]
    assert "realistic_execution" not in row.index

    kwargs = diagnose_seed_collapse.build_env_kwargs(row)

    assert kwargs["realistic_execution"] is False
    assert kwargs["rebalance_band"] == 0.05
    assert kwargs["initial_balance"] == 1000.0


def test_build_env_kwargs_nan_execution_columns_use_legacy_defaults(tmp_path) -> None:
    """Old and new rows concatenated in one CSV: old rows read back as NaN."""
    new_row = _row_dict(seed=7, realistic_execution=1, rebalance_band=0.1, initial_balance=10000.0)
    csv_path = tmp_path / "leaderboard.csv"
    pd.DataFrame([_row_dict(), new_row]).to_csv(csv_path, index=False)

    old = diagnose_seed_collapse.load_row(csv_path, "mu", "mu-phase1-baseline-refresh-0807", 3)
    new = diagnose_seed_collapse.load_row(csv_path, "mu", "mu-phase1-baseline-refresh-0807", 7)
    old_kwargs = diagnose_seed_collapse.build_env_kwargs(old)
    new_kwargs = diagnose_seed_collapse.build_env_kwargs(new)

    assert old_kwargs["realistic_execution"] is False
    assert old_kwargs["rebalance_band"] == 0.05
    assert old_kwargs["initial_balance"] == 1000.0
    assert new_kwargs["realistic_execution"] is True
    assert new_kwargs["rebalance_band"] == 0.1
    assert new_kwargs["initial_balance"] == 10000.0
