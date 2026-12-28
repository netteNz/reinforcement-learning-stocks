"""Stage 2 ExperimentSpec: risk-managed perp carry + orthogonal taker flow.

Reuses cached `experiments/crypto_carry_v1/artifacts/panel_1d.parquet` (or a synthetic
panel when `--smoke` is set). Uses fixed zero-overfit signed composites paired with:
  - raw inverse-vol bucket weighting (strictly positive raw_vol_20d)
  - long-leg distress guard (ret_7d < -25% excluded from long candidates only)
  - overlapping H-day tranche weight averaging (zero rebalance-phase luck)
  - optional strictly lagged 15% annualized portfolio vol-targeting (capped at 1.0x)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.crypto_carry_v1.spec import (
    ELIGIBLE_COL,
    MIN_AVG_QUOTE_VOL_30D,
    MIN_PRIOR_BARS,
    _build_synthetic_panel,
    _rank_zscore_by_timestamp,
    compute_forward_total_return,
    compute_realized_return,
)
from src.research.contract import REALIZED_RETURN_COL, ExperimentConfig

V1_PANEL_PATH = Path(__file__).resolve().parents[1] / "crypto_carry_v1" / "artifacts" / "panel_1d.parquet"
DISTRESS_RET_7D_THRESHOLD = -0.25
RAW_VOL_COL = "raw_vol_20d"
LONG_BLOCK_COL = "long_distress_blocked"
V2_FEATURE_COLS = ("funding_7d_mean", "basis_7d_mean", "taker_imbalance_7d")


def attach_causal_risk_columns(panel: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly causal positive raw_vol_20d and long_distress_blocked columns."""
    ordered = panel.sort_values(["symbol", "timestamp"], kind="mergesort")
    grp = ordered.groupby("symbol", sort=False)
    ret_1d = grp["close"].pct_change(1)
    ret_7d = grp["close"].pct_change(7)
    raw_vol_20d = ret_1d.groupby(ordered["symbol"], sort=False).transform(
        lambda s: s.rolling(20, min_periods=10).std()
    )
    out = panel.copy()
    out[RAW_VOL_COL] = raw_vol_20d.reindex(panel.index).astype(np.float64)
    out[LONG_BLOCK_COL] = (ret_7d < DISTRESS_RET_7D_THRESHOLD).fillna(False).reindex(panel.index)
    return out


class CryptoCarryV2Spec:
    """Pre-registered 6-trial Stage 2 risk-managed carry + taker flow experiment."""

    exp_id = "crypto_carry_v2"
    market = "crypto"
    default_export_trial = "carry_taker_t3_vt15"

    def default_configs(self, smoke: bool = False) -> list[ExperimentConfig]:
        if smoke:
            return [
                ExperimentConfig(
                    exp_id=self.exp_id,
                    market=self.market,
                    holdout_start="2025-05-01",
                    purge_bars=2,
                    embargo_bars=2,
                    n_splits=3,
                    rebalance_step=1,
                    tranche_days=3,
                    inverse_vol_col=RAW_VOL_COL,
                    long_block_col=LONG_BLOCK_COL,
                    target_vol_ann=0.15,
                    top_frac=0.25,
                    fee_bps=5.0,
                    spread_bps=5.0,
                    interval="1d",
                    params={"name": "carry_taker_t3_vt15", "variant": "carry_taker"},
                )
            ]

        base = dict(
            exp_id=self.exp_id,
            market=self.market,
            holdout_start="2025-11-01",
            purge_bars=2,
            embargo_bars=2,
            n_splits=5,
            rebalance_step=1,
            top_frac=0.2,
            fee_bps=5.0,
            spread_bps=5.0,
            interval="1d",
            inverse_vol_col=RAW_VOL_COL,
        )
        return [
            ExperimentConfig(
                **base,
                tranche_days=3,
                long_block_col=None,
                target_vol_ann=None,
                params={"name": "carry_invvol_t3", "variant": "carry"},
            ),
            ExperimentConfig(
                **base,
                tranche_days=3,
                long_block_col=LONG_BLOCK_COL,
                target_vol_ann=None,
                params={"name": "carry_distress_t3", "variant": "carry"},
            ),
            ExperimentConfig(
                **base,
                tranche_days=3,
                long_block_col=LONG_BLOCK_COL,
                target_vol_ann=None,
                params={"name": "carry_basis_t3", "variant": "carry_basis"},
            ),
            ExperimentConfig(
                **base,
                tranche_days=3,
                long_block_col=LONG_BLOCK_COL,
                target_vol_ann=None,
                params={"name": "carry_taker_t3", "variant": "carry_taker"},
            ),
            ExperimentConfig(
                **base,
                tranche_days=3,
                long_block_col=LONG_BLOCK_COL,
                target_vol_ann=0.15,
                params={"name": "carry_taker_t3_vt15", "variant": "carry_taker"},
            ),
            ExperimentConfig(
                **base,
                tranche_days=7,
                long_block_col=LONG_BLOCK_COL,
                target_vol_ann=0.15,
                params={"name": "carry_taker_t7_vt15", "variant": "carry_taker"},
            ),
        ]

    def load_panel(self, config: ExperimentConfig, smoke: bool = False) -> pd.DataFrame:
        if smoke:
            panel = _build_synthetic_panel()
        else:
            if not V1_PANEL_PATH.exists():
                raise FileNotFoundError(
                    f"Cached panel not found at {V1_PANEL_PATH}. "
                    "Run experiments/crypto_carry_v1/fetch_data.py first."
                )
            panel = pd.read_parquet(V1_PANEL_PATH)

        panel = panel.copy()
        panel["timestamp"] = pd.to_datetime(panel["timestamp"], utc=True)
        panel = panel.sort_values(["timestamp", "symbol"], kind="mergesort").reset_index(drop=True)
        panel["fwd_return"] = compute_forward_total_return(panel, horizon_days=1)
        panel[REALIZED_RETURN_COL] = compute_realized_return(panel, horizon_days=1)
        panel = attach_causal_risk_columns(panel)
        return panel

    def compute_features(self, panel: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
        """Strictly causal rank-normalized features for zero-overfit signed composites."""
        ordered = panel.sort_values(["symbol", "timestamp"], kind="mergesort")
        grp = ordered.groupby("symbol", sort=False)

        bar_num = grp.cumcount() + 1
        qvol_30d = grp["quote_volume"].transform(lambda s: s.rolling(30, min_periods=30).mean())
        eligible = (bar_num >= MIN_PRIOR_BARS) & (qvol_30d >= MIN_AVG_QUOTE_VOL_30D)

        raw_feats = pd.DataFrame(
            {
                "funding_7d_mean": grp["funding_1d"].transform(lambda s: s.rolling(7, min_periods=3).mean()),
                "basis_7d_mean": grp["basis_close"].transform(lambda s: s.rolling(7, min_periods=3).mean()),
                "taker_imbalance_7d": grp["taker_buy_ratio"].transform(lambda s: s.rolling(7, min_periods=3).mean()) - 0.5,
            },
            index=ordered.index,
        ).replace([np.inf, -np.inf], np.nan)

        ranked = _rank_zscore_by_timestamp(raw_feats, ordered["timestamp"], eligible)
        ranked[ELIGIBLE_COL] = eligible.astype(np.float64)
        return ranked.reindex(panel.index)

    def fit_predict(
        self,
        train_X: pd.DataFrame,
        train_y: pd.Series,
        test_X: pd.DataFrame,
        config: ExperimentConfig,
    ) -> pd.Series:
        variant = str(config.params.get("variant", "carry"))
        te_elig = (
            test_X[ELIGIBLE_COL].fillna(0.0) > 0.5
            if ELIGIBLE_COL in test_X.columns
            else pd.Series(True, index=test_X.index)
        )
        out = pd.Series(np.nan, index=test_X.index, name="score", dtype=np.float64)
        if not te_elig.any():
            return out

        f = test_X.loc[te_elig, "funding_7d_mean"].fillna(0.0)
        b = test_X.loc[te_elig, "basis_7d_mean"].fillna(0.0)
        t = test_X.loc[te_elig, "taker_imbalance_7d"].fillna(0.0)

        if variant == "carry":
            out.loc[te_elig] = -f
        elif variant == "carry_basis":
            out.loc[te_elig] = -0.5 * f - 0.5 * b
        elif variant == "carry_taker":
            out.loc[te_elig] = -0.5 * f - 0.25 * b + 0.25 * t
        else:
            raise ValueError(f"Unknown variant {variant!r}")
        return out


def get_spec() -> CryptoCarryV2Spec:
    return CryptoCarryV2Spec()
