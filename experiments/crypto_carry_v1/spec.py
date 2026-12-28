"""Track 1 ExperimentSpec: USD-M perp funding carry + cross-sectional momentum/reversal.

Uses cached panel from fetch_data.py (`experiments/crypto_carry_v1/artifacts/panel_1d.parquet`),
or a deterministic synthetic panel when `--smoke` is set.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.research.contract import REALIZED_RETURN_COL, ExperimentConfig

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
MIN_AVG_QUOTE_VOL_30D = 5_000_000.0
MIN_PRIOR_BARS = 30
# Longer gaps are trading halts (ICP, 109 days in 2022), not holes in the archive.
MAX_ARCHIVE_GAP_DAYS = 5
FEATURE_COLS = (
    "funding_1d",
    "funding_7d_mean",
    "funding_30d_zscore",
    "basis_close",
    "basis_7d_mean",
    "taker_buy_ratio",
    "taker_imbalance_7d",
    "ret_1d",
    "ret_7d",
    "ret_30d",
    "vol_20d",
    "vol_scaled_mom_30d",
    "log_quote_vol_30d",
)
ELIGIBLE_COL = "__eligible__"


def _build_synthetic_panel(n_days: int = 180) -> pd.DataFrame:
    """Deterministic offline panel for unit tests and --smoke runs."""
    rng = np.random.default_rng(7)
    symbols = [
        "BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD", "ADA-USD",
        "DOGE-USD", "AVAX-USD", "LINK-USD", "DOT-USD", "LTC-USD", "BCH-USD",
        "ATOM-USD", "UNI-USD", "AAVE-USD", "NEAR-USD",
    ]
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D", tz="UTC")
    rows: list[dict[str, Any]] = []
    for sym in symbols:
        eps = rng.normal(0.0, 0.025, size=n_days)
        funding = rng.normal(0.0003, 0.0006, size=n_days)
        # Plant mild negative carry tilt + short-term reversal for smoke verification.
        rets = np.zeros(n_days)
        for t in range(1, n_days):
            rets[t] = -2.5 * funding[t - 1] - 0.08 * rets[t - 1] + eps[t]
        prices = 50.0 * np.exp(np.cumsum(rets))
        qvol = rng.uniform(20e6, 200e6, size=n_days)
        tbr = np.clip(0.5 + 2.0 * rets + rng.normal(0.0, 0.05, size=n_days), 0.1, 0.9)
        basis = 0.8 * funding + rng.normal(0.0, 0.0005, size=n_days)
        for t, dt in enumerate(dates):
            rows.append(
                {
                    "timestamp": dt,
                    "symbol": sym,
                    "raw_symbol": sym.replace("-USD", "USDT"),
                    "open": float(prices[t]),
                    "high": float(prices[t] * 1.01),
                    "low": float(prices[t] * 0.99),
                    "close": float(prices[t]),
                    "volume": float(qvol[t] / prices[t]),
                    "quote_volume": float(qvol[t]),
                    "count": 50000.0,
                    "taker_buy_quote_volume": float(qvol[t] * tbr[t]),
                    "taker_buy_ratio": float(tbr[t]),
                    "funding_1d": float(funding[t]),
                    "fwd_funding_1d": float(funding[t + 1]) if t + 1 < n_days else np.nan,
                    "basis_close": float(basis[t]),
                }
            )
    return pd.DataFrame(rows)


def compute_forward_total_return(panel: pd.DataFrame, horizon_days: int) -> pd.Series:
    """Compute exact perp total return over `horizon_days` contiguous UTC calendar days.

    r_long(t -> t+h) = (C_{t+h} - C_t) / C_t - sum_{k=1..h} fwd_funding_1d(t+k-1)
    Missing calendar days (delistings / gaps) yield NaN — never stitched.
    """
    if horizon_days < 1:
        raise ValueError(f"horizon_days must be >= 1, got {horizon_days}")

    ordered = panel.sort_values(["symbol", "timestamp"], kind="mergesort")
    ts = pd.to_datetime(ordered["timestamp"], utc=True)
    grp = ordered.groupby("symbol", sort=False)

    close = ordered["close"].astype(float)
    future_close = grp["close"].shift(-horizon_days).astype(float)
    future_ts = grp["timestamp"].shift(-horizon_days)
    contiguous = (pd.to_datetime(future_ts, utc=True) - ts) == pd.Timedelta(days=horizon_days)

    price_ret = (future_close - close) / close
    funding_sum = pd.Series(0.0, index=ordered.index, dtype=np.float64)
    for k in range(horizon_days):
        step_f = grp["fwd_funding_1d"].shift(-k).astype(float)
        funding_sum = funding_sum + step_f

    total_ret = (price_ret - funding_sum).where(contiguous)
    return total_ret.reindex(panel.index)


def compute_realized_return(panel: pd.DataFrame, horizon_days: int) -> pd.Series:
    """Best-known P&L return for each row; equals `compute_forward_total_return` where that exists.

    Only rows it leaves NaN are filled, for portfolio scoring (never for training or rank IC):
      - close at t+h exists but funding is missing: price move less whatever funding is known
      - archive gap: exit at the next close, if it is within MAX_ARCHIVE_GAP_DAYS of the last bar due
      - data ends inside the window: exit at the last close in the window
    Rows with no usable later price, or whose window runs past the end of the panel, stay NaN.
    """
    out = compute_forward_total_return(panel, horizon_days)
    ts = pd.to_datetime(panel["timestamp"], utc=True)
    panel_end = ts.max()
    horizon = pd.Timedelta(days=horizon_days)
    latest_exit = horizon + pd.Timedelta(days=MAX_ARCHIVE_GAP_DAYS - 1)

    for _, grp in panel.assign(timestamp=ts).groupby("symbol", sort=False):
        grp = grp.sort_values("timestamp", kind="mergesort")
        times = pd.DatetimeIndex(grp["timestamp"])
        close = grp["close"].to_numpy(dtype=np.float64)
        funding = grp["fwd_funding_1d"].fillna(0.0).to_numpy(dtype=np.float64)
        for i in np.flatnonzero(out.loc[grp.index].isna().to_numpy()):
            due = times[i] + horizon
            if due > panel_end:
                continue
            j = int(times.searchsorted(due))  # first bar at or after the exit date
            if j == len(times) or times[j] > times[i] + latest_exit:
                j -= 1  # no timely bar: fall back to the last close inside the window
            if j > i:
                out.loc[grp.index[i]] = close[j] / close[i] - 1.0 - funding[i:j].sum()
    return out


def _rank_zscore_by_timestamp(
    df: pd.DataFrame,
    timestamps: pd.Series,
    eligible: pd.Series,
) -> pd.DataFrame:
    """Cross-sectionally rank-normalize each feature to [-1, 1] per UTC timestamp.

    Computed strictly within each timestamp across eligible coins only (zero look-ahead).
    """
    out = pd.DataFrame(index=df.index, dtype=np.float64)
    elig_mask = eligible.astype(bool)
    for col in df.columns:
        vals = df[col].where(elig_mask)
        pct = vals.groupby(timestamps, sort=False).rank(pct=True, na_option="keep")
        # Map (0, 1] ranks symmetrically to [-1, 1], neutral 0.0 for missing feature values.
        out[col] = ((pct - 0.5) * 2.0).where(elig_mask, np.nan)
    return out


class CryptoCarrySpec:
    """Stage 1 cross-sectional perp funding carry + order flow + momentum spec."""

    exp_id = "crypto_carry_v1"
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
                    top_frac=0.25,
                    fee_bps=5.0,
                    spread_bps=5.0,
                    interval="1d",
                    params={"model": "ridge", "horizon_days": 1, "l2": 10.0},
                )
            ]

        configs: list[ExperimentConfig] = []
        for h in (1, 3, 7):
            purge = max(h + 1, 2)
            embargo = max(h, 2)
            # 1. Zero-parameter pure carry baseline (baseline 5+5 bps = 10 bps one-way).
            configs.append(
                ExperimentConfig(
                    exp_id=self.exp_id,
                    market=self.market,
                    holdout_start="2025-11-01",
                    purge_bars=purge,
                    embargo_bars=embargo,
                    n_splits=5,
                    rebalance_step=h,
                    top_frac=0.2,
                    fee_bps=5.0,
                    spread_bps=5.0,
                    interval="1d",
                    params={"model": "carry_baseline", "horizon_days": h},
                )
            )
            # 2. Cross-sectional Ridge across maker / baseline / stressed cost tiers.
            for fee, spread in ((2.0, 3.0), (5.0, 5.0), (10.0, 10.0)):
                configs.append(
                    ExperimentConfig(
                        exp_id=self.exp_id,
                        market=self.market,
                        holdout_start="2025-11-01",
                        purge_bars=purge,
                        embargo_bars=embargo,
                        n_splits=5,
                        rebalance_step=h,
                        top_frac=0.2,
                        fee_bps=fee,
                        spread_bps=spread,
                        interval="1d",
                        params={"model": "ridge", "horizon_days": h, "l2": 10.0},
                    )
                )
            # 3. Regularized shallow XGBoost (baseline cost tier).
            configs.append(
                ExperimentConfig(
                    exp_id=self.exp_id,
                    market=self.market,
                    holdout_start="2025-11-01",
                    purge_bars=purge,
                    embargo_bars=embargo,
                    n_splits=5,
                    rebalance_step=h,
                    top_frac=0.2,
                    fee_bps=5.0,
                    spread_bps=5.0,
                    interval="1d",
                    params={"model": "xgboost", "horizon_days": h},
                )
            )
        return configs

    def load_panel(self, config: ExperimentConfig, smoke: bool = False) -> pd.DataFrame:
        if smoke:
            panel = _build_synthetic_panel()
        else:
            path = ARTIFACTS_DIR / f"panel_{config.interval}.parquet"
            if not path.exists():
                raise FileNotFoundError(
                    f"Cached panel not found at {path}. Run experiments/crypto_carry_v1/fetch_data.py first."
                )
            panel = pd.read_parquet(path)

        panel = panel.copy()
        panel["timestamp"] = pd.to_datetime(panel["timestamp"], utc=True)
        panel = panel.sort_values(["timestamp", "symbol"], kind="mergesort").reset_index(drop=True)
        horizon_days = int(config.params.get("horizon_days", 1))
        panel["fwd_return"] = compute_forward_total_return(panel, horizon_days=horizon_days)
        panel[REALIZED_RETURN_COL] = compute_realized_return(panel, horizon_days=horizon_days)
        return panel

    def compute_features(self, panel: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
        """Compute strictly causal rolling features + per-timestamp cross-sectional rank-z."""
        ordered = panel.sort_values(["symbol", "timestamp"], kind="mergesort")
        grp = ordered.groupby("symbol", sort=False)

        close = ordered["close"].astype(float)
        qvol = ordered["quote_volume"].astype(float)
        funding = ordered["funding_1d"].astype(float)
        basis = ordered["basis_close"].astype(float)
        tbr = ordered["taker_buy_ratio"].astype(float)

        # Strictly causal point-in-time liquidity eligibility (trailing 30d avg >= $5M, >= 30 bars).
        bar_num = grp.cumcount() + 1
        qvol_30d = grp["quote_volume"].transform(lambda s: s.rolling(30, min_periods=30).mean())
        eligible = (bar_num >= MIN_PRIOR_BARS) & (qvol_30d >= MIN_AVG_QUOTE_VOL_30D)

        ret_1d = grp["close"].pct_change(1)
        ret_7d = grp["close"].pct_change(7)
        ret_30d = grp["close"].pct_change(30)
        vol_20d = ret_1d.groupby(ordered["symbol"], sort=False).transform(
            lambda s: s.rolling(20, min_periods=10).std()
        )

        f_mean_7 = grp["funding_1d"].transform(lambda s: s.rolling(7, min_periods=3).mean())
        f_mean_30 = grp["funding_1d"].transform(lambda s: s.rolling(30, min_periods=10).mean())
        f_std_30 = grp["funding_1d"].transform(lambda s: s.rolling(30, min_periods=10).std())
        f_z_30 = (funding - f_mean_30) / f_std_30.replace(0.0, np.nan)

        basis_mean_7 = grp["basis_close"].transform(lambda s: s.rolling(7, min_periods=3).mean())
        tbr_mean_7 = grp["taker_buy_ratio"].transform(lambda s: s.rolling(7, min_periods=3).mean())

        raw_feats = pd.DataFrame(
            {
                "funding_1d": funding,
                "funding_7d_mean": f_mean_7,
                "funding_30d_zscore": f_z_30,
                "basis_close": basis,
                "basis_7d_mean": basis_mean_7,
                "taker_buy_ratio": tbr,
                "taker_imbalance_7d": tbr_mean_7 - 0.5,
                "ret_1d": ret_1d,
                "ret_7d": ret_7d,
                "ret_30d": ret_30d,
                "vol_20d": vol_20d,
                "vol_scaled_mom_30d": ret_30d / vol_20d.replace(0.0, np.nan),
                "log_quote_vol_30d": np.log1p(qvol_30d.clip(lower=0.0)),
            },
            index=ordered.index,
        )
        raw_feats = raw_feats.replace([np.inf, -np.inf], np.nan)

        # Rank-normalize strictly within each timestamp across eligible liquid coins.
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
        model_name = str(config.params.get("model", "ridge"))
        feat_cols = [c for c in FEATURE_COLS if c in test_X.columns]

        tr_elig = train_X[ELIGIBLE_COL].fillna(0.0) > 0.5 if ELIGIBLE_COL in train_X.columns else pd.Series(True, index=train_X.index)
        te_elig = test_X[ELIGIBLE_COL].fillna(0.0) > 0.5 if ELIGIBLE_COL in test_X.columns else pd.Series(True, index=test_X.index)

        out = pd.Series(np.nan, index=test_X.index, name="score", dtype=np.float64)
        if not te_elig.any():
            return out

        if model_name == "carry_baseline":
            # Zero-parameter pure carry: short high positive funding, long negative/low funding.
            out.loc[te_elig] = -test_X.loc[te_elig, "funding_7d_mean"].fillna(0.0).to_numpy(dtype=np.float64)
            return out

        valid_tr = tr_elig & train_y.replace([np.inf, -np.inf], np.nan).notna()
        if valid_tr.sum() < 50:
            return out

        X_tr = train_X.loc[valid_tr, feat_cols].fillna(0.0).to_numpy(dtype=np.float64)
        y_tr = np.clip(train_y.loc[valid_tr].to_numpy(dtype=np.float64), -0.5, 0.5)
        X_te = test_X.loc[te_elig, feat_cols].fillna(0.0).to_numpy(dtype=np.float64)

        if model_name == "ridge":
            l2 = float(config.params.get("l2", 10.0))
            xtx = X_tr.T @ X_tr + l2 * np.eye(X_tr.shape[1])
            xty = X_tr.T @ y_tr
            coef = np.linalg.solve(xtx, xty)
            out.loc[te_elig] = X_te @ coef
            return out

        if model_name == "xgboost":
            from xgboost import XGBRegressor

            model = XGBRegressor(
                max_depth=3,
                n_estimators=120,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.7,
                reg_lambda=5.0,
                min_child_weight=50,
                random_state=42,
                n_jobs=4,
                tree_method="hist",
            )
            model.fit(X_tr, y_tr)
            out.loc[te_elig] = model.predict(X_te)
            return out

        raise ValueError(f"Unknown model {model_name!r}")


def get_spec() -> CryptoCarrySpec:
    return CryptoCarrySpec()
