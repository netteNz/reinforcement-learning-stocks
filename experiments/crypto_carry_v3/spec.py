"""Stage 3 ExperimentSpec: risk-managed perp carry + taker flow + causal BTC-beta hedge.

Reuses cached `experiments/crypto_carry_v1/artifacts/panel_1d.parquet` and `CryptoCarryV2Spec`
feature engineering (`carry_taker` composite), adding strictly causal rolling BTC-beta
estimation so `long_short_bucket_metrics` can neutralize ex-ante portfolio beta using
`BTC-USD` perp with full L1 turnover and funding accounting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.crypto_carry_v1.spec import (
    _build_synthetic_panel,
    compute_forward_total_return,
    compute_realized_return,
)
from experiments.crypto_carry_v2.spec import (
    LONG_BLOCK_COL,
    RAW_VOL_COL,
    V1_PANEL_PATH,
    CryptoCarryV2Spec,
    attach_causal_risk_columns,
)
from src.research.contract import REALIZED_RETURN_COL, ExperimentConfig

HEDGE_SYMBOL = "BTC-USD"
BETA_30_COL = "btc_beta_30d"
BETA_60_COL = "btc_beta_60d"


def attach_causal_btc_betas(
    panel: pd.DataFrame,
    windows: tuple[int, ...] = (30, 60),
    hedge_symbol: str = HEDGE_SYMBOL,
    min_periods: int = 15,
) -> pd.DataFrame:
    """Attach strictly causal rolling BTC betas (`btc_beta_<w>d`) clipped to [0.0, 2.5]."""
    ordered = panel.sort_values(["symbol", "timestamp"], kind="mergesort")
    ret_1d = ordered.groupby("symbol", sort=False)["close"].pct_change(1)

    btc_mask = ordered["symbol"] == hedge_symbol
    btc_ret_by_ts = (
        ret_1d.loc[btc_mask]
        .groupby(ordered.loc[btc_mask, "timestamp"])
        .last()
    )
    btc_ret_aligned = ordered["timestamp"].map(btc_ret_by_ts).astype(np.float64)

    out = panel.copy()
    work = pd.DataFrame({"symbol": ordered["symbol"], "r": ret_1d, "rb": btc_ret_aligned}, index=ordered.index)
    work["r_rb"] = work["r"] * work["rb"]
    work["rb_sq"] = work["rb"] * work["rb"]

    for w in windows:
        col = f"btc_beta_{w}d"
        grp = work.groupby("symbol", sort=False)
        # Rolling sample covariance / variance via expanding-free rolling sums on aligned pairs.
        valid = work["r"].notna() & work["rb"].notna()
        v_work = pd.DataFrame(
            {
                "symbol": work["symbol"],
                "r": work["r"].where(valid),
                "rb": work["rb"].where(valid),
                "r_rb": work["r_rb"].where(valid),
                "rb_sq": work["rb_sq"].where(valid),
            },
            index=work.index,
        )
        vg = v_work.groupby("symbol", sort=False)
        cnt = vg["r"].transform(lambda s: s.rolling(w, min_periods=min_periods).count())
        sum_r = vg["r"].transform(lambda s: s.rolling(w, min_periods=min_periods).sum())
        sum_rb = vg["rb"].transform(lambda s: s.rolling(w, min_periods=min_periods).sum())
        sum_rrb = vg["r_rb"].transform(lambda s: s.rolling(w, min_periods=min_periods).sum())
        sum_rbsq = vg["rb_sq"].transform(lambda s: s.rolling(w, min_periods=min_periods).sum())

        cov_num = sum_rrb - (sum_r * sum_rb) / cnt.replace(0.0, np.nan)
        var_den = sum_rbsq - (sum_rb * sum_rb) / cnt.replace(0.0, np.nan)
        beta = (cov_num / var_den.where(var_den > 1e-10)).clip(0.0, 2.5).fillna(1.0)
        beta = beta.where(ordered["symbol"] != hedge_symbol, 1.0)
        out[col] = beta.reindex(panel.index).astype(np.float64)

    return out


class CryptoCarryV3Spec:
    """Pre-registered 6-trial local `1d` BTC-beta hedge comparison vs `crypto_carry_v2`."""

    exp_id = "crypto_carry_v3"
    market = "crypto"
    default_export_trial = "b30_hedged_t3_vt15"

    def __init__(self) -> None:
        self._v2 = CryptoCarryV2Spec()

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
                    fee_bps=5.0,
                    spread_bps=5.0,
                    interval="1d",
                    params={"name": "b30_hedged_t3_vt15", "variant": "carry_taker"},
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
            long_block_col=LONG_BLOCK_COL,
            beta_hedge_cap=0.75,
        )
        return [
            ExperimentConfig(
                **base,
                tranche_days=3,
                target_vol_ann=0.15,
                beta_col=None,
                beta_hedge_symbol=None,
                params={"name": "v2_unhedged_t3_vt15", "variant": "carry_taker"},
            ),
            ExperimentConfig(
                **base,
                tranche_days=3,
                target_vol_ann=0.15,
                beta_col=BETA_30_COL,
                beta_hedge_symbol=HEDGE_SYMBOL,
                params={"name": "b30_hedged_t3_vt15", "variant": "carry_taker"},
            ),
            ExperimentConfig(
                **base,
                tranche_days=3,
                target_vol_ann=0.15,
                beta_col=BETA_60_COL,
                beta_hedge_symbol=HEDGE_SYMBOL,
                params={"name": "b60_hedged_t3_vt15", "variant": "carry_taker"},
            ),
            ExperimentConfig(
                **base,
                tranche_days=3,
                target_vol_ann=None,
                beta_col=BETA_30_COL,
                beta_hedge_symbol=HEDGE_SYMBOL,
                params={"name": "b30_hedged_t3", "variant": "carry_taker"},
            ),
            ExperimentConfig(
                **base,
                tranche_days=7,
                target_vol_ann=0.15,
                beta_col=BETA_60_COL,
                beta_hedge_symbol=HEDGE_SYMBOL,
                params={"name": "b60_hedged_t7_vt15", "variant": "carry_taker"},
            ),
            ExperimentConfig(
                **base,
                tranche_days=3,
                target_vol_ann=0.20,
                beta_col=BETA_30_COL,
                beta_hedge_symbol=HEDGE_SYMBOL,
                params={"name": "b30_hedged_t3_vt20", "variant": "carry_taker"},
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
        panel = attach_causal_btc_betas(panel, windows=(30, 60), hedge_symbol=HEDGE_SYMBOL)
        return panel

    def compute_features(self, panel: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
        return self._v2.compute_features(panel, config)

    def fit_predict(
        self,
        train_X: pd.DataFrame,
        train_y: pd.Series,
        test_X: pd.DataFrame,
        config: ExperimentConfig,
    ) -> pd.Series:
        return self._v2.fit_predict(train_X, train_y, test_X, config)


def get_spec() -> CryptoCarryV3Spec:
    return CryptoCarryV3Spec()
