"""ExperimentSpec for crypto_carry_4h_v1: does a learned 4h-feature ranker beat the carry formula?

Three pre-registered trials on the same coins, prices and portfolio rule. See HYPOTHESIS.md.
"""

from __future__ import annotations

import gc
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from experiments.crypto_carry_4h_v1 import panel as pnl
from experiments.crypto_carry_4h_v1.fetch_data import (
    ARTIFACTS_DIR,
    PANEL_FILE,
    check_manifest,
    load_excluded,
)
from experiments.crypto_carry_v1.spec import (
    ELIGIBLE_COL,
    FEATURE_COLS,
    CryptoCarrySpec,
    _rank_zscore_by_timestamp,
)
from experiments.crypto_carry_v2.spec import (
    LONG_BLOCK_COL,
    RAW_VOL_COL,
    CryptoCarryV2Spec,
    attach_causal_risk_columns,
)
from experiments.crypto_carry_v3.spec import BETA_30_COL, HEDGE_SYMBOL, attach_causal_btc_betas
from experiments.edgar_diff_v2.spec import assert_committed
from src.research.contract import ExperimentConfig

EXP_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP_DIR.parents[1]
HOLDOUT_START = "2025-11-01"
PREREGISTERED = ("HYPOTHESIS.md", "excluded_symbols.csv", "spec.py", "panel.py", "fetch_data.py", "run_sweep.py")

CONTROL_TRIAL = "fixed_carry_taker"
RIDGE_TRIAL = "ridge_rank"
PRIMARY_TRIAL = "xgb_rank"
ALL_FEATURES: tuple[str, ...] = (*FEATURE_COLS, *pnl.FEATURE_4H_COLS)
DAY_COL = "__day__"  # Ranking group; passthrough, never a model feature.
HEDGE_READY_COL = "__hedge_ready__"

MIN_TRAIN_ROWS = 50
MIN_GROUP_SIZE = 10
XGB_SEEDS = (1, 2, 3, 4, 5)
XGB_ROUNDS = 300
XGB_PARAMS: dict[str, Any] = {
    "objective": "rank:pairwise",
    "tree_method": "hist",
    "max_depth": 3,
    "eta": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 50,
    "reg_lambda": 10,
    # "mean" samples pairs evenly. "topk" pairs only around the current top scores, which tilts
    # even noise-trained models against extreme-feature coins (HYPOTHESIS.md, amendment 1).
    "lambdarank_pair_method": "mean",
    "lambdarank_num_pair_per_sample": 1,
}


def assert_preregistered(exp_dir: Path = EXP_DIR, root_dir: Path = ROOT_DIR) -> None:
    """Refuse to score real data unless the frozen files are committed and unmodified."""
    assert_committed([exp_dir / name for name in PREREGISTERED], root_dir)


@lru_cache(maxsize=1)
def require_cuda() -> None:
    """XGBoost falls back to CPU with only a warning, so train a probe and read back its device."""
    import xgboost as xgb

    if not xgb.build_info().get("USE_CUDA"):
        raise RuntimeError("This xgboost build has no CUDA support")
    probe = xgb.DMatrix(np.arange(8.0).reshape(4, 2), label=np.arange(4.0))
    booster = xgb.train({"device": "cuda", "tree_method": "hist"}, probe, num_boost_round=1)
    device = json.loads(booster.save_config())["learner"]["generic_param"]["device"]
    if not device.startswith("cuda"):
        raise RuntimeError(f"CUDA is not available (xgboost used {device!r}); refusing to fall back")


def day_ranks(values: pd.Series, days: pd.Series) -> tuple[pd.Series, pd.Series]:
    """(average rank within day, number of values that day)."""
    grouped = values.groupby(days)
    return grouped.rank(), grouped.transform("count")


def ridge_target(y: pd.Series, days: pd.Series) -> pd.Series:
    """Per-day percentile rank, centred so every day has mean zero, in (-1, 1)."""
    rank, count = day_ranks(y, days)
    return ((rank - 0.5) / count - 0.5) * 2.0


def quintiles(y: pd.Series, days: pd.Series) -> pd.Series:
    rank, count = day_ranks(y, days)
    return np.floor((rank - 0.5) / count * 5).clip(0, 4)


def shuffle_within_day(y: pd.Series, days: pd.Series, seed: int = 0) -> pd.Series:
    """Leak check: permute labels among the labelled rows of each day."""
    rng = np.random.default_rng(seed)
    return y.groupby(days).transform(lambda s: rng.permutation(s.to_numpy()))


class CryptoCarry4hSpec:
    """Fixed carry formula, ridge on ranks, and an XGBoost pairwise ranker."""

    exp_id = "crypto_carry_4h_v1"
    market = "crypto"
    # The shared merge would count 3 trials in the DSR instead of 36.
    merge_script = "experiments/crypto_carry_4h_v1/run_sweep.py"

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR, *, require_prereg: bool = True) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.require_prereg = require_prereg
        self.on_fit: Callable[[], None] | None = None  # Progress hook, once per fold.
        self._v1 = CryptoCarrySpec()
        self._v2 = CryptoCarryV2Spec()

    def default_configs(self, smoke: bool = False) -> list[ExperimentConfig]:
        timing: dict[str, Any] = (
            {"holdout_start": "2024-09-01", "n_splits": 3, "min_train_periods": 60}
            if smoke
            else {"holdout_start": HOLDOUT_START, "n_splits": 5, "min_train_periods": 365}
        )
        overrides: dict[str, Any] = (
            {"device": "cpu", "rounds": 20, "xgb": {"min_child_weight": 1}} if smoke else {}
        )
        return [
            ExperimentConfig(
                exp_id=self.exp_id,
                market=self.market,
                interval="1d",
                label_horizon_bars=2,
                purge_bars=3,
                embargo_bars=2,
                tranche_days=3,
                top_frac=0.2,
                fee_bps=5.0,
                spread_bps=5.0,
                inverse_vol_col=RAW_VOL_COL,
                long_block_col=LONG_BLOCK_COL,
                target_vol_ann=0.15,
                vol_target_lag=1,
                beta_col=BETA_30_COL,
                beta_hedge_symbol=HEDGE_SYMBOL,
                beta_hedge_cap=0.75,
                params={"name": name, "model": model, "variant": "carry_taker", **overrides},
                **timing,
            )
            for name, model in (
                (CONTROL_TRIAL, "fixed_carry"),
                (RIDGE_TRIAL, "ridge"),
                (PRIMARY_TRIAL, "xgb"),
            )
        ]

    def load_panel(self, config: ExperimentConfig, smoke: bool = False) -> pd.DataFrame:
        if smoke:
            panel = pnl.build_synthetic_panel()
        else:
            # Checked here as well as in run_sweep so scripts/run_experiment.py cannot skip it.
            if self.require_prereg:
                assert_preregistered()
            check_manifest(self.artifacts_dir)
            panel = pd.read_parquet(self.artifacts_dir / PANEL_FILE)
            panel["timestamp"] = pd.to_datetime(panel["timestamp"], utc=True)
            if (panel["timestamp"] >= pd.Timestamp(HOLDOUT_START, tz="UTC")).any():
                raise ValueError(f"Panel contains rows on or after {HOLDOUT_START}")
            if set(panel["raw_symbol"]) & set(load_excluded()):
                raise ValueError("Panel contains excluded symbols; rerun fetch_data")
        panel = panel.sort_values(["timestamp", "symbol"], kind="mergesort").reset_index(drop=True)
        panel = attach_causal_risk_columns(panel)
        return attach_causal_btc_betas(panel, windows=(30,), hedge_symbol=HEDGE_SYMBOL)

    def compute_features(self, panel: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
        """24 cross-sectional ranks (missing = 0), eligibility, day key and hedge readiness."""
        daily = self._v1.compute_features(panel, config)  # 13 ranks + eligibility
        eligible = daily[ELIGIBLE_COL] > 0.5
        four_hour = _rank_zscore_by_timestamp(
            panel[list(pnl.FEATURE_4H_COLS)].astype(float), panel["timestamp"], eligible
        )
        out = pd.concat([daily, four_hour], axis=1)
        out[list(ALL_FEATURES)] = out[list(ALL_FEATURES)].fillna(0.0)
        timestamps = pd.to_datetime(panel["timestamp"], utc=True)
        out[DAY_COL] = (timestamps - pd.Timestamp("1970-01-01", tz="UTC")).dt.days
        ready = (
            (panel["symbol"] == HEDGE_SYMBOL)
            & eligible
            & np.isfinite(panel[RAW_VOL_COL])
            & np.isfinite(panel[BETA_30_COL])
        )
        out[HEDGE_READY_COL] = ready.astype(np.float64)
        return out

    def fit_predict(
        self,
        train_X: pd.DataFrame,
        train_y: pd.Series,
        test_X: pd.DataFrame,
        config: ExperimentConfig,
    ) -> pd.Series:
        eligible = test_X[ELIGIBLE_COL] > 0.5
        out = pd.Series(np.nan, index=test_X.index, name="score", dtype=np.float64)
        if eligible.any():
            # The harness silently skips the hedge when BTC is missing, so stop instead.
            unhedged = np.setdiff1d(
                test_X.loc[eligible, DAY_COL], test_X.loc[test_X[HEDGE_READY_COL] > 0.5, DAY_COL]
            )
            if unhedged.size:
                first = pd.Timestamp("1970-01-01") + pd.Timedelta(days=int(unhedged[0]))
                raise ValueError(
                    f"{HEDGE_SYMBOL} lacks score, vol or beta on {unhedged.size} scored day(s), "
                    f"first {first.date()}"
                )
            model = str(config.params["model"])
            if model == "fixed_carry":
                out = self._v2.fit_predict(train_X, train_y, test_X, config)
            elif model in ("ridge", "xgb"):
                X_train, y, days = self._training_rows(train_X, train_y, config)
                features = list(ALL_FEATURES)
                X_test = test_X.loc[eligible, features].to_numpy(dtype=np.float64)
                if model == "ridge":
                    out.loc[eligible] = _ridge(X_train, y, days, X_test, config)
                else:
                    out.loc[eligible] = _xgb_rank(
                        X_train, y, days, X_test, test_X.loc[eligible, DAY_COL], config
                    )
            else:
                raise ValueError(f"Unknown model {model!r}")
        if self.on_fit is not None:
            self.on_fit()
        return out

    def _training_rows(
        self, train_X: pd.DataFrame, train_y: pd.Series, config: ExperimentConfig
    ) -> tuple[np.ndarray, pd.Series, pd.Series]:
        """Eligible labelled rows, sorted by day."""
        labelled = (train_X[ELIGIBLE_COL] > 0.5) & np.isfinite(train_y)
        order = train_X.loc[labelled, DAY_COL].sort_values(kind="mergesort").index
        days = train_X.loc[order, DAY_COL]
        y = train_y.loc[order]
        if config.params.get("shuffle_labels"):
            y = shuffle_within_day(y, days, int(config.params.get("shuffle_seed", 0))).loc[order]
        return train_X.loc[order, list(ALL_FEATURES)].to_numpy(dtype=np.float64), y, days


def _require_rows(n: int) -> None:
    if n < MIN_TRAIN_ROWS:
        raise ValueError(f"Only {n} usable training rows; need at least {MIN_TRAIN_ROWS}")


def _ridge(
    X_train: np.ndarray, y: pd.Series, days: pd.Series, X_test: np.ndarray, config: ExperimentConfig
) -> np.ndarray:
    _require_rows(len(y))
    target = ridge_target(y, days).to_numpy(dtype=np.float64)
    l2 = float(config.params.get("l2", 10.0))
    coef = np.linalg.solve(X_train.T @ X_train + l2 * np.eye(X_train.shape[1]), X_train.T @ target)
    return X_test @ coef


def _xgb_rank(
    X_train: np.ndarray,
    y: pd.Series,
    days: pd.Series,
    X_test: np.ndarray,
    test_days: pd.Series,
    config: ExperimentConfig,
) -> np.ndarray:
    """Average over seeds of each seed's within-day percentile ranks."""
    import xgboost as xgb

    keep = (days.groupby(days).transform("size") >= MIN_GROUP_SIZE).to_numpy()
    _require_rows(int(keep.sum()))
    X_train, y, days = X_train[keep], y.loc[keep], days.loc[keep]
    device = str(config.params.get("device", "cuda"))
    if device.startswith("cuda"):
        require_cuda()
    params = {**XGB_PARAMS, **config.params.get("xgb", {}), "device": device}
    rounds = int(config.params.get("rounds", XGB_ROUNDS))

    dtrain = xgb.DMatrix(X_train, label=quintiles(y, days).to_numpy(), qid=days.to_numpy(dtype=np.int64))
    dtest = xgb.DMatrix(X_test)
    total = np.zeros(len(X_test), dtype=np.float64)
    keys = test_days.to_numpy()
    for seed in XGB_SEEDS:
        booster = xgb.train({**params, "seed": seed}, dtrain, num_boost_round=rounds)
        total += pd.Series(booster.predict(dtest)).groupby(keys).rank(pct=True).to_numpy()
        del booster
    del dtrain, dtest
    gc.collect()  # Frees GPU buffers before the next fold.
    return total / len(XGB_SEEDS)


def get_spec() -> CryptoCarry4hSpec:
    return CryptoCarry4hSpec()
