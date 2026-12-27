"""Unit tests for EnsembleAgent production_ready gating in src/trading_agent.py."""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.trading_agent import EnsembleAgent


def _make_stub_ensemble(obs_dim: int = 18) -> SimpleNamespace:
    model = SimpleNamespace(observation_space=SimpleNamespace(shape=(obs_dim,)))
    return SimpleNamespace(models={0: model}, exit_manager=None)


def _write_config(tmp_path: Path) -> Path:
    cfg = {
        "unval": {"active_seeds": [0], "production_ready": False},
        "unset": {"active_seeds": [0]},
        "nullval": {"active_seeds": [0], "production_ready": None},
        "mon": {"active_seeds": [0], "production_ready": "monitor"},
        "ready": {"active_seeds": [0], "production_ready": True},
    }
    p = tmp_path / "ensemble_config.json"
    p.write_text(json.dumps(cfg), encoding="utf-8")
    return p


@pytest.mark.parametrize("ticker", ["unval", "unset", "nullval"])
def test_production_ready_false_raises_by_default(tmp_path: Path, ticker: str) -> None:
    cfg_path = _write_config(tmp_path)
    with pytest.raises(RuntimeError, match="production_ready=false"):
        EnsembleAgent(_make_stub_ensemble(), str(cfg_path), ticker)


def test_production_ready_false_warns_when_allowed(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path)
    with pytest.warns(UserWarning, match="allow_unvalidated=True"):
        agent = EnsembleAgent(_make_stub_ensemble(), str(cfg_path), "unval", allow_unvalidated=True)
    assert agent.ticker == "unval"
    assert agent.expected_obs_shape == (18,)


def test_production_ready_monitor_warns_and_loads(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path)
    with pytest.warns(UserWarning, match="production_ready='monitor'"):
        agent = EnsembleAgent(_make_stub_ensemble(), str(cfg_path), "mon")
    assert agent.ticker == "mon"


def test_production_ready_true_loads_without_warning(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        agent = EnsembleAgent(_make_stub_ensemble(), str(cfg_path), "ready")
    assert agent.ticker == "ready"
    assert caught == []


def test_missing_ticker_raises_value_error(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path)
    with pytest.raises(ValueError, match="not in config"):
        EnsembleAgent(_make_stub_ensemble(), str(cfg_path), "nope")
