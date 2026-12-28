"""US-venue ExperimentSpec: Hyperliquid USD-M perp carry + causal BTC-beta hedge.

Replays the frozen `crypto_carry_v2`/`v3` mechanics (zero re-tuning of weights,
windows, thresholds, tranche days, or vol-target) on Hyperliquid hourly-aggregated
daily data (`experiments/hyperliquid_carry_v1/artifacts/panel_1d.parquet`).

Hyperliquid omits historical `taker_buy_quote_volume`, so only the exact frozen
`carry` (`-f`) and `carry_basis` (`-0.5 * f - 0.5 * b`) composites are evaluated.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.crypto_carry_v1.spec import (
    ELIGIBLE_COL,
    MIN_PRIOR_BARS,
    _build_synthetic_panel,
    _rank_zscore_by_timestamp,
    compute_forward_total_return,
    compute_realized_return,
)
from experiments.crypto_carry_v2.spec import (
    LONG_BLOCK_COL,
    RAW_VOL_COL,
    attach_causal_risk_columns,
)
from experiments.crypto_carry_v3.spec import (
    BETA_30_COL,
    HEDGE_SYMBOL,
    attach_causal_btc_betas,
)
from src.research.contract import REALIZED_RETURN_COL, ExperimentConfig

HL_PANEL_PATH = Path(__file__).resolve().parent / "artifacts" / "panel_1d.parquet"
# Lower than Binance's $5M floor to accommodate Hyperliquid's early-2024 volume ramp.
MIN_AVG_QUOTE_VOL_30D = 1_000_000.0


class HyperliquidCarryV1Spec:
    """Pre-registered 6-trial frozen US-venue transfer test on Hyperliquid."""

    exp_id = "hyperliquid_carry_v1"
    market = "crypto"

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
                    beta_col=BETA_30_COL,
                    beta_hedge_symbol=HEDGE_SYMBOL,
                    beta_hedge_cap=0.75,
                    top_frac=0.25,
                    fee_bps=2.5,
                    spread_bps=2.5,
                    interval="1d",
                    params={"name": "hl_carry_basis_b30_t3_vt15", "variant": "carry_basis"},
                )
            ]

        base = dict(
            exp_id=self.exp_id,
            market=self.market,
            holdout_start="2025-11-01",
            purge_bars=2,
            embargo_bars=2,
            n_splits=4,
            rebalance_step=1,
            tranche_days=3,
            top_frac=0.2,
            interval="1d",
            inverse_vol_col=RAW_VOL_COL,
            long_block_col=LONG_BLOCK_COL,
            beta_hedge_cap=0.75,
        )
        return [
            ExperimentConfig(
                **base,
                target_vol_ann=0.15,
                beta_col=None,
                beta_hedge_symbol=None,
                fee_bps=2.5,
                spread_bps=2.5,
                params={"name": "hl_carry_unhedged_t3_vt15", "variant": "carry"},
            ),
            ExperimentConfig(
                **base,
                target_vol_ann=0.15,
                beta_col=BETA_30_COL,
                beta_hedge_symbol=HEDGE_SYMBOL,
                fee_bps=2.5,
                spread_bps=2.5,
                params={"name": "hl_carry_b30_t3_vt15", "variant": "carry"},
            ),
            ExperimentConfig(
                **base,
                target_vol_ann=0.15,
                beta_col=None,
                beta_hedge_symbol=None,
                fee_bps=2.5,
                spread_bps=2.5,
                params={"name": "hl_carry_basis_unhedged_t3_vt15", "variant": "carry_basis"},
            ),
            ExperimentConfig(
                **base,
                target_vol_ann=0.15,
                beta_col=BETA_30_COL,
                beta_hedge_symbol=HEDGE_SYMBOL,
                fee_bps=2.5,
                spread_bps=2.5,
                params={"name": "hl_carry_basis_b30_t3_vt15", "variant": "carry_basis"},
            ),
            ExperimentConfig(
                **base,
                target_vol_ann=0.15,
                beta_col=BETA_30_COL,
                beta_hedge_symbol=HEDGE_SYMBOL,
                fee_bps=4.5,
                spread_bps=5.0,
                params={"name": "hl_carry_basis_b30_t3_vt15_taker", "variant": "carry_basis"},
            ),
            ExperimentConfig(
                **base,
                target_vol_ann=0.20,
                beta_col=BETA_30_COL,
                beta_hedge_symbol=HEDGE_SYMBOL,
                fee_bps=2.5,
                spread_bps=2.5,
                params={"name": "hl_carry_b30_t3_vt20", "variant": "carry"},
            ),
        ]

    def load_panel(self, config: ExperimentConfig, smoke: bool = False) -> pd.DataFrame:
        if smoke:
            panel = _build_synthetic_panel()
        else:
            if not HL_PANEL_PATH.exists():
                raise FileNotFoundError(
                    f"Cached Hyperliquid panel not found at {HL_PANEL_PATH}. "
                    "Run experiments/hyperliquid_carry_v1/fetch_data.py first."
                )
            panel = pd.read_parquet(HL_PANEL_PATH)

        panel = panel.copy()
        panel["timestamp"] = pd.to_datetime(panel["timestamp"], utc=True)
        panel = panel.sort_values(["timestamp", "symbol"], kind="mergesort").reset_index(drop=True)
        panel["fwd_return"] = compute_forward_total_return(panel, horizon_days=1)
        panel[REALIZED_RETURN_COL] = compute_realized_return(panel, horizon_days=1)
        panel = attach_causal_risk_columns(panel)
        panel = attach_causal_btc_betas(panel, windows=(30,), hedge_symbol=HEDGE_SYMBOL)
        return panel

    def compute_features(self, panel: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
        """Strictly causal rank-normalized funding & premium basis features."""
        ordered = panel.sort_values(["symbol", "timestamp"], kind="mergesort")
        grp = ordered.groupby("symbol", sort=False)

        bar_num = grp.cumcount() + 1
        qvol_30d = grp["quote_volume"].transform(lambda s: s.rolling(30, min_periods=30).mean())
        eligible = (bar_num >= MIN_PRIOR_BARS) & (qvol_30d >= MIN_AVG_QUOTE_VOL_30D)

        raw_feats = pd.DataFrame(
            {
                "funding_7d_mean": grp["funding_1d"].transform(lambda s: s.rolling(7, min_periods=3).mean()),
                "basis_7d_mean": grp["basis_close"].transform(lambda s: s.rolling(7, min_periods=3).mean()),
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

        if variant == "carry":
            out.loc[te_elig] = -f
        elif variant == "carry_basis":
            out.loc[te_elig] = -0.5 * f - 0.5 * b
        else:
            raise ValueError(f"Unknown variant {variant!r}")
        return out


def get_spec() -> HyperliquidCarryV1Spec:
    return HyperliquidCarryV1Spec()
