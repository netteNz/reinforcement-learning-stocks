"""Synthetic cross-sectional template experiment for offline harness verification.

Runs in < 2 seconds with zero network access via:
    python scripts/run_experiment.py --exp experiments._template.spec --smoke --merge-shards
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.research.contract import ExperimentConfig


class TemplateExperimentSpec:
    """Minimal deterministic ExperimentSpec demonstrating the harness contract."""

    exp_id = "template_synthetic"
    market = "stocks"

    def default_configs(self, smoke: bool = False) -> list[ExperimentConfig]:
        if smoke:
            return [
                ExperimentConfig(
                    exp_id=self.exp_id,
                    market=self.market,
                    holdout_start="2025-07-01",
                    purge_bars=2,
                    embargo_bars=2,
                    n_splits=3,
                    top_frac=0.25,
                    fee_bps=2.0,
                    spread_bps=3.0,
                    params={"lookback": 5, "l2": 1.0},
                ),
            ]
        return [
            ExperimentConfig(
                exp_id=self.exp_id,
                market=self.market,
                holdout_start="2025-07-01",
                purge_bars=2,
                embargo_bars=2,
                n_splits=4,
                top_frac=0.25,
                fee_bps=2.0,
                spread_bps=3.0,
                params={"lookback": lb, "l2": l2},
            )
            for lb in (5, 10)
            for l2 in (0.1, 1.0)
        ]

    def load_panel(self, config: ExperimentConfig, smoke: bool = False) -> pd.DataFrame:
        rng = np.random.default_rng(42)
        n_days = 120 if smoke else 240
        symbols = ["AAPL", "AMD", "AMZN", "GOOGL", "META", "MSFT", "MU", "NVDA", "QQQ", "SPY", "TSM", "INTC"]
        dates = pd.bdate_range("2025-01-02", periods=n_days, tz="UTC")

        rows = []
        for sym in symbols:
            # Plant a mild mean-reverting cross-sectional signal so IC is reproducibly non-zero.
            eps = rng.normal(0.0, 0.015, size=n_days)
            rets = np.zeros(n_days)
            for t in range(1, n_days):
                rets[t] = -0.15 * rets[t - 1] + eps[t]
            prices = 100.0 * np.exp(np.cumsum(rets))
            fwd_ret = np.roll(rets, -1)
            fwd_ret[-1] = np.nan
            for t, dt in enumerate(dates):
                rows.append(
                    {
                        "timestamp": dt,
                        "symbol": sym,
                        "close": float(prices[t]),
                        "ret_1d": float(rets[t]),
                        "fwd_return": float(fwd_ret[t]),
                    }
                )
        return pd.DataFrame(rows)

    def compute_features(self, panel: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
        lookback = int(config.params.get("lookback", 5))
        ordered = panel.sort_values(["symbol", "timestamp"])
        grp = ordered.groupby("symbol", sort=False)["ret_1d"]
        feats = pd.DataFrame(index=ordered.index)
        feats["rev_1d"] = -ordered["ret_1d"]
        feats["rev_mean"] = -grp.transform(lambda s: s.rolling(lookback, min_periods=1).mean())
        feats["vol"] = grp.transform(lambda s: s.rolling(lookback, min_periods=2).std()).fillna(0.01)
        return feats.reindex(panel.index).fillna(0.0)

    def fit_predict(
        self,
        train_X: pd.DataFrame,
        train_y: pd.Series,
        test_X: pd.DataFrame,
        config: ExperimentConfig,
    ) -> pd.Series:
        valid = train_y.replace([np.inf, -np.inf], np.nan).notna()
        X_tr = train_X.loc[valid].to_numpy(dtype=np.float64)
        y_tr = train_y.loc[valid].to_numpy(dtype=np.float64)
        l2 = float(config.params.get("l2", 1.0))

        # Closed-form ridge regression (zero extra deps, deterministic).
        xtx = X_tr.T @ X_tr + l2 * np.eye(X_tr.shape[1])
        xty = X_tr.T @ y_tr
        coef = np.linalg.solve(xtx, xty)
        preds = test_X.to_numpy(dtype=np.float64) @ coef
        return pd.Series(preds, index=test_X.index, name="score")


def get_spec() -> TemplateExperimentSpec:
    return TemplateExperimentSpec()
