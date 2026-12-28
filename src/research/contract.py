"""Contracts for pluggable research experiments and v2 dashboard signal exports."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import pandas as pd

# Matches trading-dashboard backend/app.py _RL_SYMBOL_RE so exported files
# resolve cleanly via GET /api/signals/<symbol> for both stocks and crypto.
_DASHBOARD_SYMBOL_RE = re.compile(r"^[A-Z0-9.\-]{1,12}$")
_VALID_MARKETS = frozenset({"stocks", "crypto"})
REQUIRED_PANEL_COLS = ("timestamp", "symbol", "close", "fwd_return")
# Optional panel column: best-known P&L return for coins whose `fwd_return` is missing. Used only
# to score portfolios. Training targets and rank IC always use `fwd_return`.
REALIZED_RETURN_COL = "realized_return"


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration for a single pre-registered experiment trial."""

    exp_id: str
    market: str
    holdout_start: str  # ISO date YYYY-MM-DD; rows >= holdout_start stay locked
    purge_bars: int = 5
    embargo_bars: int = 5
    n_splits: int = 5
    top_frac: float = 0.2
    fee_bps: float = 5.0
    spread_bps: float = 5.0
    long_only: bool = False
    interval: str = "1d"
    rebalance_step: int = 1
    tranche_days: int = 1
    inverse_vol_col: str | None = None
    long_block_col: str | None = None
    target_vol_ann: float | None = None
    beta_col: str | None = None
    beta_hedge_symbol: str | None = None
    beta_hedge_cap: float = 0.75
    label_horizon_bars: int | None = None
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.exp_id or not self.exp_id.strip():
            raise ValueError("exp_id must be non-empty")
        if self.market not in _VALID_MARKETS:
            raise ValueError(f"market must be one of {sorted(_VALID_MARKETS)}, got {self.market!r}")
        if not (0.0 < self.top_frac <= 0.5):
            raise ValueError(f"top_frac must be in (0, 0.5], got {self.top_frac}")
        if self.purge_bars < 0 or self.embargo_bars < 0:
            raise ValueError("purge_bars and embargo_bars must be >= 0")
        if self.n_splits < 1:
            raise ValueError("n_splits must be >= 1")
        if self.rebalance_step < 1:
            raise ValueError("rebalance_step must be >= 1")
        if self.tranche_days < 1:
            raise ValueError("tranche_days must be >= 1")
        if self.target_vol_ann is not None and self.target_vol_ann <= 0.0:
            raise ValueError(f"target_vol_ann must be > 0 when set, got {self.target_vol_ann}")
        if self.beta_hedge_cap < 0.0:
            raise ValueError(f"beta_hedge_cap must be >= 0, got {self.beta_hedge_cap}")
        if self.label_horizon_bars is not None and self.label_horizon_bars < 1:
            raise ValueError(
                f"label_horizon_bars must be >= 1 when set, got {self.label_horizon_bars}"
            )
        # Validate ISO date eagerly so vault splits never fail mid-run.
        pd.Timestamp(self.holdout_start, tz="UTC")

    @property
    def resolved_label_horizon_bars(self) -> int:
        """Number of trailing dev bars whose forward label window can touch holdout_start."""
        if self.label_horizon_bars is not None:
            return int(self.label_horizon_bars)
        if "horizon_days" in self.params:
            return max(int(self.params["horizon_days"]), 1)
        return max(int(self.rebalance_step), 1)


@runtime_checkable
class ExperimentSpec(Protocol):
    """Protocol implemented by each isolated experiment under experiments/<id>/spec.py."""

    exp_id: str
    market: str

    def default_configs(self, smoke: bool = False) -> list[ExperimentConfig]:
        ...

    def load_panel(self, config: ExperimentConfig, smoke: bool = False) -> pd.DataFrame:
        """Return DataFrame containing at least timestamp, symbol, close, fwd_return."""
        ...

    def compute_features(self, panel: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
        """Return causal feature matrix aligned with panel.index (no look-ahead)."""
        ...

    def fit_predict(
        self,
        train_X: pd.DataFrame,
        train_y: pd.Series,
        test_X: pd.DataFrame,
        config: ExperimentConfig,
    ) -> pd.Series:
        """Fit on train fold and return cross-sectional scores aligned with test_X.index."""
        ...


def _validate_symbol(symbol: str) -> str:
    clean = symbol.strip().upper()
    if not _DASHBOARD_SYMBOL_RE.match(clean):
        raise ValueError(
            f"Invalid dashboard symbol {symbol!r}; must match {_DASHBOARD_SYMBOL_RE.pattern}"
        )
    return clean


def _simulate_equity_summary(
    signals: list[dict[str, Any]], initial_balance: float = 1000.0
) -> dict[str, Any]:
    """Compute lightweight simulated long/flat stats for v1 dashboard panel parity."""
    if not signals:
        return {
            "simulated_return_pct": 0.0,
            "simulated_max_dd_pct": 0.0,
            "simulated_final_balance": round(initial_balance, 2),
            "simulated_trade_count": 0,
        }

    balance = initial_balance
    shares = 0.0
    entry_price = 0.0
    trade_count = 0
    peak = initial_balance
    max_dd = 0.0

    for sig in signals:
        price = float(sig["price"])
        if price <= 0.0:
            continue
        action = int(sig["action"])
        if action == 1 and shares == 0.0:
            shares = (balance * 0.8) / price
            entry_price = price
            trade_count += 1
        elif action == 0 and shares > 0.0:
            balance = balance - (shares * entry_price) + (shares * price)
            shares = 0.0
            trade_count += 1

        current = balance + (shares * price) if shares > 0.0 else balance
        peak = max(peak, current)
        if peak > 0.0:
            max_dd = max(max_dd, (peak - current) / peak * 100.0)

    if shares > 0.0:
        final_price = float(signals[-1]["price"])
        balance = balance - (shares * entry_price) + (shares * final_price)

    ret_pct = (balance - initial_balance) / initial_balance * 100.0
    return {
        "simulated_return_pct": round(ret_pct, 2),
        "simulated_max_dd_pct": round(max_dd, 2),
        "simulated_final_balance": round(balance, 2),
        "simulated_trade_count": int(trade_count),
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)
    return path


def build_signal_export_v2(
    *,
    symbol: str,
    interval: str,
    exp_id: str,
    market: str,
    signals: list[dict[str, Any]],
    research_metrics: dict[str, Any],
    production_ready: bool = False,
    model_count: int = 1,
    leaderboard_model_count: int | None = None,
    avg_sharpe: float | None = None,
    max_sharpe: float | None = None,
) -> dict[str, Any]:
    """Build a v2 dashboard signal payload backward-compatible with v1 consumers."""
    clean_symbol = _validate_symbol(symbol)
    if market not in _VALID_MARKETS:
        raise ValueError(f"market must be one of {sorted(_VALID_MARKETS)}, got {market!r}")

    net_sharpe = float(research_metrics.get("net_sharpe", 0.0))
    normalized_signals = [
        {
            "date": int(s["date"]),
            "price": float(s["price"]),
            "action": int(s["action"]),
            "confidence": float(s["confidence"]),
            "signal_score": float(s.get("signal_score", 0.0)),
            "rank_pct": float(s["rank_pct"]) if s.get("rank_pct") is not None else None,
            "reason": str(s.get("reason", "")),
        }
        for s in signals
    ]

    return {
        # v1 keys consumed by trading-dashboard today
        "symbol": clean_symbol,
        "interval": interval,
        "last_updated_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_count": int(model_count),
        "ensemble_metrics": _simulate_equity_summary(normalized_signals),
        "leaderboard_aggregate": {
            "model_count": int(leaderboard_model_count if leaderboard_model_count is not None else model_count),
            "avg_sharpe": round(float(avg_sharpe if avg_sharpe is not None else net_sharpe), 4),
            "max_sharpe": round(float(max_sharpe if max_sharpe is not None else net_sharpe), 4),
        },
        "signals": normalized_signals,
        # Additive v2 keys for cross-experiment alignment and safety gating
        "schema_version": 2,
        "exp_id": exp_id,
        "market": market,
        "production_ready": bool(production_ready),
        "research_metrics": dict(research_metrics),
    }


def write_signal_export_v2(payload: dict[str, Any], out_dir: Path) -> Path:
    """Atomically write `<symbol>_signals.json` into out_dir."""
    clean_symbol = _validate_symbol(str(payload["symbol"]))
    return _atomic_write_json(Path(out_dir) / f"{clean_symbol.lower()}_signals.json", payload)


def write_rankings_export(
    *,
    exp_id: str,
    market: str,
    as_of_utc: str,
    rankings_rows: list[dict[str, Any]],
    out_dir: Path,
) -> Path:
    """Atomically write compact cross-sectional rankings JSON for an experiment."""
    if market not in _VALID_MARKETS:
        raise ValueError(f"market must be one of {sorted(_VALID_MARKETS)}, got {market!r}")
    payload = {
        "schema_version": 2,
        "exp_id": exp_id,
        "market": market,
        "as_of_utc": as_of_utc,
        "rankings": rankings_rows,
    }
    return _atomic_write_json(Path(out_dir) / f"rankings_{exp_id}.json", payload)
