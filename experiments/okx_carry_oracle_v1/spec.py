"""Cross-venue ExperimentSpec: OKX USDT-SWAP signal oracle executed on Hyperliquid.

Replays the frozen `crypto_carry_v2`/`v3` portfolio mechanics (zero formula re-tuning)
using keyless OKX `bar=1Dutc` signal columns left-merged onto the Hyperliquid execution
panel (`experiments/hyperliquid_carry_v1/artifacts/panel_1d.parquet`).

Pre-registered cumulative carry trials: 36 prior + 2 frozen OKX trials = 38 (`DSR(38)`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from experiments.crypto_carry_v1.spec import (
    ELIGIBLE_COL,
    MIN_PRIOR_BARS,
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
from experiments.hyperliquid_carry_v1.spec import (
    HL_PANEL_PATH,
    MIN_AVG_QUOTE_VOL_30D,
)
from src.research.contract import REALIZED_RETURN_COL, ExperimentConfig

OKX_PANEL_PATH = Path(__file__).resolve().parent / "artifacts" / "okx_panel_1d.parquet"
HOLDOUT_START = "2025-11-01"
# Prior crypto carry trials: v1(15) + v2(6) + v3(6) + hl_v1(6) + 4h_v1(3) = 36.
N_PRIOR_CARRY_TRIALS = 36
N_OKX_TRIALS = 2
N_TRIALS_TOTAL = N_PRIOR_CARRY_TRIALS + N_OKX_TRIALS

# Precomputed causally on OKX history before left-merging onto HL so 2023 warmup is preserved.
_OKX_BAR_NUM_COL = "okx_bar_num"
_OKX_QVOL_30D_COL = "okx_qvol_30d"
_OKX_FUND_7D_RAW_COL = "okx_funding_7d_raw"
_OKX_BASIS_7D_RAW_COL = "okx_basis_7d_raw"
OKX_SIGNAL_COLS = ("okx_funding_7d_mean", "okx_basis_7d_mean")


def _build_synthetic_cross_venue_panel(
    n_days: int = 180,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build deterministic offline (hl_panel, okx_panel, bn_panel) for tests and --smoke."""
    rng = np.random.default_rng(19)
    symbols = [
        "BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD", "ADA-USD",
        "DOGE-USD", "AVAX-USD", "LINK-USD", "DOT-USD", "LTC-USD", "BCH-USD",
        "ATOM-USD", "UNI-USD", "AAVE-USD", "NEAR-USD",
    ]
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D", tz="UTC")
    hl_rows: list[dict[str, Any]] = []
    okx_rows: list[dict[str, Any]] = []
    bn_rows: list[dict[str, Any]] = []

    for sym in symbols:
        true_funding = rng.normal(0.00025, 0.0006, size=n_days)
        eps = rng.normal(0.0, 0.02, size=n_days)
        rets = np.zeros(n_days)
        for t in range(1, n_days):
            # Mild negative carry tilt so smoke metrics remain non-degenerate and informative.
            rets[t] = -3.0 * true_funding[t - 1] - 0.05 * rets[t - 1] + eps[t]
        prices = 100.0 * np.exp(np.cumsum(rets))

        hl_qvol = rng.uniform(5e6, 80e6, size=n_days)
        okx_qvol = rng.uniform(10e6, 120e6, size=n_days)
        bn_qvol = rng.uniform(20e6, 200e6, size=n_days)

        okx_fund = true_funding + rng.normal(0.0, 0.00012, size=n_days)
        bn_fund = true_funding + rng.normal(0.0, 0.00010, size=n_days)
        hl_fund = true_funding + rng.normal(0.0, 0.00018, size=n_days)

        okx_basis = 0.85 * true_funding + rng.normal(0.0, 0.0003, size=n_days)
        bn_basis = 0.85 * true_funding + rng.normal(0.0, 0.0003, size=n_days)
        hl_basis = 0.80 * true_funding + rng.normal(0.0, 0.0004, size=n_days)
        bn_tbr = np.clip(0.5 + 1.5 * rets + rng.normal(0.0, 0.04, size=n_days), 0.1, 0.9)

        raw_bn = sym.replace("-USD", "USDT")
        raw_okx = sym.replace("-USD", "-USDT-SWAP")
        for t, dt in enumerate(dates):
            px = float(prices[t])
            fwd_f_hl = float(hl_fund[t + 1]) if t + 1 < n_days else np.nan
            fwd_f_okx = float(okx_fund[t + 1]) if t + 1 < n_days else np.nan
            fwd_f_bn = float(bn_fund[t + 1]) if t + 1 < n_days else np.nan
            hl_rows.append(
                {
                    "timestamp": dt,
                    "symbol": sym,
                    "raw_symbol": sym.replace("-USD", ""),
                    "open": px,
                    "high": px * 1.01,
                    "low": px * 0.99,
                    "close": px,
                    "volume": float(hl_qvol[t] / px),
                    "quote_volume": float(hl_qvol[t]),
                    "count": 10000.0,
                    "funding_1d": float(hl_fund[t]),
                    "fwd_funding_1d": fwd_f_hl,
                    "basis_close": float(hl_basis[t]),
                }
            )
            okx_rows.append(
                {
                    "timestamp": dt,
                    "symbol": sym,
                    "raw_symbol": raw_okx,
                    "open": px,
                    "high": px * 1.01,
                    "low": px * 0.99,
                    "close": px,
                    "volume": float(okx_qvol[t] / px),
                    "quote_volume": float(okx_qvol[t]),
                    "mark_close": float(px * (1.0 + okx_basis[t])),
                    "index_close": px,
                    "basis_close": float(okx_basis[t]),
                    "funding_1d": float(okx_fund[t]),
                    "fwd_funding_1d": fwd_f_okx,
                }
            )
            bn_rows.append(
                {
                    "timestamp": dt,
                    "symbol": sym,
                    "raw_symbol": raw_bn,
                    "open": px,
                    "high": px * 1.01,
                    "low": px * 0.99,
                    "close": px,
                    "volume": float(bn_qvol[t] / px),
                    "quote_volume": float(bn_qvol[t]),
                    "count": 50000.0,
                    "taker_buy_quote_volume": float(bn_qvol[t] * bn_tbr[t]),
                    "taker_buy_ratio": float(bn_tbr[t]),
                    "funding_1d": float(bn_fund[t]),
                    "fwd_funding_1d": fwd_f_bn,
                    "basis_close": float(bn_basis[t]),
                }
            )

    return pd.DataFrame(hl_rows), pd.DataFrame(okx_rows), pd.DataFrame(bn_rows)


def prepare_okx_signal_frame(
    okx_panel: pd.DataFrame,
    *,
    holdout_start: str = HOLDOUT_START,
    allow_holdout: bool = False,
) -> pd.DataFrame:
    """Validate locked holdout boundary and precompute strictly causal OKX rolling inputs."""
    okx = okx_panel.copy()
    okx["timestamp"] = pd.to_datetime(okx["timestamp"], utc=True)
    if okx.empty:
        raise ValueError("OKX panel is empty.")

    cutoff = pd.Timestamp(holdout_start, tz="UTC")
    if not allow_holdout and okx["timestamp"].max() >= cutoff:
        raise ValueError(
            f"Holdout vault violation: OKX panel contains timestamp "
            f"{okx['timestamp'].max():%Y-%m-%d} >= {holdout_start}."
        )

    okx = okx.sort_values(["symbol", "timestamp"], kind="mergesort").reset_index(drop=True)
    grp = okx.groupby("symbol", sort=False)

    out = pd.DataFrame(
        {
            "timestamp": okx["timestamp"],
            "symbol": okx["symbol"].astype(str),
            "okx_quote_volume": pd.to_numeric(okx["quote_volume"], errors="coerce"),
            "okx_funding_1d": pd.to_numeric(okx["funding_1d"], errors="coerce"),
            "okx_basis_close": pd.to_numeric(okx["basis_close"], errors="coerce"),
            _OKX_BAR_NUM_COL: grp.cumcount() + 1,
            _OKX_QVOL_30D_COL: grp["quote_volume"].transform(
                lambda s: pd.to_numeric(s, errors="coerce").rolling(30, min_periods=30).mean()
            ),
            _OKX_FUND_7D_RAW_COL: grp["funding_1d"].transform(
                lambda s: pd.to_numeric(s, errors="coerce").rolling(7, min_periods=3).mean()
            ),
            _OKX_BASIS_7D_RAW_COL: grp["basis_close"].transform(
                lambda s: pd.to_numeric(s, errors="coerce").rolling(7, min_periods=3).mean()
            ),
        }
    )
    return out


def merge_okx_onto_hl(
    hl_panel: pd.DataFrame,
    okx_panel: pd.DataFrame,
    *,
    holdout_start: str = HOLDOUT_START,
    allow_holdout: bool = False,
) -> pd.DataFrame:
    """Left-merge causal OKX signal columns onto HL execution panel and attach risk columns."""
    okx_sig = prepare_okx_signal_frame(
        okx_panel,
        holdout_start=holdout_start,
        allow_holdout=allow_holdout,
    )
    panel = hl_panel.copy()
    panel["timestamp"] = pd.to_datetime(panel["timestamp"], utc=True)
    panel["symbol"] = panel["symbol"].astype(str)
    panel = panel.merge(
        okx_sig,
        on=["timestamp", "symbol"],
        how="left",
        validate="one_to_one",
    )
    panel = panel.sort_values(["timestamp", "symbol"], kind="mergesort").reset_index(drop=True)
    panel["fwd_return"] = compute_forward_total_return(panel, horizon_days=1)
    panel[REALIZED_RETURN_COL] = compute_realized_return(panel, horizon_days=1)
    panel = attach_causal_risk_columns(panel)
    panel = attach_causal_btc_betas(panel, windows=(30,), hedge_symbol=HEDGE_SYMBOL)
    return panel


class OkxCarryOracleV1Spec:
    """Pre-registered 2-trial frozen OKX-signal -> Hyperliquid-execution carry oracle."""

    exp_id = "okx_carry_oracle_v1"
    market = "crypto"
    default_export_trial = "okx_carry_basis_b30_t3_vt15"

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
                    label_horizon_bars=1,
                    params={"name": "okx_carry_basis_b30_t3_vt15", "variant": "carry_basis"},
                )
            ]

        base = dict(
            exp_id=self.exp_id,
            market=self.market,
            holdout_start=HOLDOUT_START,
            purge_bars=2,
            embargo_bars=2,
            n_splits=4,
            rebalance_step=1,
            tranche_days=3,
            top_frac=0.20,
            fee_bps=2.5,
            spread_bps=2.5,
            interval="1d",
            inverse_vol_col=RAW_VOL_COL,
            long_block_col=LONG_BLOCK_COL,
            target_vol_ann=0.15,
            beta_col=BETA_30_COL,
            beta_hedge_symbol=HEDGE_SYMBOL,
            beta_hedge_cap=0.75,
            label_horizon_bars=1,
        )
        return [
            ExperimentConfig(
                **base,
                params={"name": "okx_carry_b30_t3_vt15", "variant": "carry"},
            ),
            ExperimentConfig(
                **base,
                params={"name": "okx_carry_basis_b30_t3_vt15", "variant": "carry_basis"},
            ),
        ]

    def load_panel(
        self,
        config: ExperimentConfig,
        smoke: bool = False,
        *,
        allow_holdout: bool = False,
    ) -> pd.DataFrame:
        if smoke:
            hl_panel, okx_panel, _ = _build_synthetic_cross_venue_panel()
            return merge_okx_onto_hl(
                hl_panel,
                okx_panel,
                holdout_start=HOLDOUT_START,
                allow_holdout=allow_holdout,
            )

        if not HL_PANEL_PATH.exists():
            raise FileNotFoundError(
                f"Cached Hyperliquid panel not found at {HL_PANEL_PATH}. "
                "Run experiments/hyperliquid_carry_v1/fetch_data.py first."
            )
        if not OKX_PANEL_PATH.exists():
            raise FileNotFoundError(
                f"Cached OKX panel not found at {OKX_PANEL_PATH}. "
                "Run python -m experiments.okx_carry_oracle_v1.fetch_data first."
            )
        hl_panel = pd.read_parquet(HL_PANEL_PATH)
        okx_panel = pd.read_parquet(OKX_PANEL_PATH)
        return merge_okx_onto_hl(
            hl_panel,
            okx_panel,
            holdout_start=HOLDOUT_START,
            allow_holdout=allow_holdout,
        )

    def compute_features(self, panel: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
        """Strictly causal rank-normalized OKX carry & basis features on joint eligibility."""
        ordered = panel.sort_values(["symbol", "timestamp"], kind="mergesort")
        grp = ordered.groupby("symbol", sort=False)

        hl_bar_num = grp.cumcount() + 1
        hl_qvol_30d = grp["quote_volume"].transform(
            lambda s: pd.to_numeric(s, errors="coerce").rolling(30, min_periods=30).mean()
        )
        hl_eligible = (hl_bar_num >= MIN_PRIOR_BARS) & (hl_qvol_30d >= MIN_AVG_QUOTE_VOL_30D)

        okx_funding_1d = pd.to_numeric(ordered["okx_funding_1d"], errors="coerce")
        if {_OKX_BAR_NUM_COL, _OKX_QVOL_30D_COL, _OKX_FUND_7D_RAW_COL, _OKX_BASIS_7D_RAW_COL}.issubset(
            ordered.columns
        ):
            okx_bar_num = pd.to_numeric(ordered[_OKX_BAR_NUM_COL], errors="coerce").fillna(0)
            okx_qvol_30d = pd.to_numeric(ordered[_OKX_QVOL_30D_COL], errors="coerce")
            okx_fund_7d = pd.to_numeric(ordered[_OKX_FUND_7D_RAW_COL], errors="coerce")
            okx_basis_7d = pd.to_numeric(ordered[_OKX_BASIS_7D_RAW_COL], errors="coerce")
        else:
            # Fallback when callers pass a panel containing only raw okx_* columns.
            okx_qvol = pd.to_numeric(ordered["okx_quote_volume"], errors="coerce")
            okx_basis = pd.to_numeric(ordered["okx_basis_close"], errors="coerce")
            okx_bar_num = okx_qvol.notna().groupby(ordered["symbol"], sort=False).cumsum()
            okx_qvol_30d = okx_qvol.groupby(ordered["symbol"], sort=False).transform(
                lambda s: s.rolling(30, min_periods=30).mean()
            )
            okx_fund_7d = okx_funding_1d.groupby(ordered["symbol"], sort=False).transform(
                lambda s: s.rolling(7, min_periods=3).mean()
            )
            okx_basis_7d = okx_basis.groupby(ordered["symbol"], sort=False).transform(
                lambda s: s.rolling(7, min_periods=3).mean()
            )

        okx_eligible = (
            (okx_bar_num >= MIN_PRIOR_BARS)
            & (okx_qvol_30d >= MIN_AVG_QUOTE_VOL_30D)
            & np.isfinite(okx_funding_1d)
        )
        eligible = hl_eligible & okx_eligible

        raw_feats = pd.DataFrame(
            {
                "okx_funding_7d_mean": okx_fund_7d,
                "okx_basis_7d_mean": okx_basis_7d,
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

        f = test_X.loc[te_elig, "okx_funding_7d_mean"].fillna(0.0)
        b = test_X.loc[te_elig, "okx_basis_7d_mean"].fillna(0.0)

        if variant == "carry":
            out.loc[te_elig] = -f
        elif variant == "carry_basis":
            out.loc[te_elig] = -0.5 * f - 0.5 * b
        else:
            raise ValueError(f"Unknown variant {variant!r}")
        return out


def get_spec() -> OkxCarryOracleV1Spec:
    return OkxCarryOracleV1Spec()
