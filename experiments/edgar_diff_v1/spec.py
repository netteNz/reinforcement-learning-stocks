"""Track 2 ExperimentSpec: SEC EDGAR same-form filing diff cross-sectional alpha."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from experiments.crypto_carry_v1.spec import _rank_zscore_by_timestamp
from experiments.edgar_diff_v1.universe import UNIVERSE_25
from src.market_impact import almgren_chriss_cost
from src.research.contract import ExperimentConfig

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
ELIGIBLE_COL = "__eligible__"
MAX_STALE_DAYS = 95

SCORE_COLS: tuple[str, ...] = (
    "lex_tfidf_dist",
    "lex_jaccard_diff",
    "lex_len_delta",
    "lex_risk_word_delta",
    "finbert_pos_prob",
    "finbert_neg_prob",
    "finbert_net_sent",
    "llm_risk_delta",
    "llm_guidance_tone",
    "llm_novelty",
    # Diagnostic only (flat ~0.9 in live calibration); never weighted into composites.
    "llm_confidence",
)

VARIANTS: tuple[str, ...] = (
    "lexical_only",
    "finbert_only",
    "llm_risk_only",
    "llm_composite",
    "lexical_finbert",
    "all_3_layers",
)


def assemble_daily_panel(
    prices_df: pd.DataFrame,
    diffs_df: pd.DataFrame,
    max_stale_days: int = MAX_STALE_DAYS,
) -> pd.DataFrame:
    """Causally align filing scores onto daily prices with a <= max_stale_days forward-fill cap."""
    prices = prices_df.copy()
    prices["timestamp"] = pd.to_datetime(prices["timestamp"], utc=True).dt.normalize()
    prices = prices.sort_values(["symbol", "timestamp"], kind="mergesort").reset_index(drop=True)

    # Strictly causal 20-day realized volatility for inverse-vol weighting & AC impact check.
    ret_1d = prices.groupby("symbol", sort=False)["close"].pct_change(1)
    prices["raw_vol_20d"] = ret_1d.groupby(prices["symbol"], sort=False).transform(
        lambda s: s.rolling(20, min_periods=10).std()
    )

    present_scores = [c for c in SCORE_COLS if c in diffs_df.columns]
    if diffs_df.empty or not present_scores:
        for col in present_scores:
            prices[col] = np.nan
        return prices.sort_values(["timestamp", "symbol"], kind="mergesort").reset_index(drop=True)

    diffs = diffs_df.copy()
    diffs["t_eff"] = pd.to_datetime(diffs["t_eff"], utc=True).dt.normalize()
    diffs = diffs.dropna(subset=["t_eff"])

    # Collapse multiple same-day filings for the same symbol deterministically by mean.
    agg_diffs = diffs.groupby(["symbol", "t_eff"], as_index=False)[present_scores].mean()
    # Match timestamp storage unit (ns vs us across pandas versions) before merge_asof.
    agg_diffs["t_eff"] = agg_diffs["t_eff"].astype(prices["timestamp"].dtype)

    left_sorted = prices.sort_values(["timestamp", "symbol"], kind="mergesort")
    right_sorted = agg_diffs.sort_values(["t_eff", "symbol"], kind="mergesort")

    # Backward merge_asof guarantees zero look-ahead and nulls signals older than max_stale_days.
    merged = pd.merge_asof(
        left_sorted,
        right_sorted,
        left_on="timestamp",
        right_on="t_eff",
        by="symbol",
        direction="backward",
        tolerance=pd.Timedelta(days=int(max_stale_days)),
        allow_exact_matches=True,
    )
    return merged.sort_values(["timestamp", "symbol"], kind="mergesort").reset_index(drop=True)


def _build_synthetic_panel(n_days: int = 200) -> pd.DataFrame:
    """Deterministic offline panel matching UNIVERSE_25 for unit tests and --smoke."""
    rng = np.random.default_rng(17)
    dates = pd.bdate_range("2025-01-02", periods=n_days, tz="UTC")
    rows: list[dict[str, Any]] = []
    for sym_idx, sym in enumerate(UNIVERSE_25):
        base_risk = rng.normal(0.0, 0.35, size=n_days)
        rets = np.zeros(n_days)
        for t in range(1, n_days):
            rets[t] = -0.002 * base_risk[t - 1] + rng.normal(0.0, 0.015)
        prices = 100.0 * np.exp(np.cumsum(rets))
        vol = np.abs(rng.normal(0.016, 0.004, size=n_days)) + 0.005
        qvol = rng.uniform(80e6, 800e6, size=n_days)
        for t, dt in enumerate(dates):
            fwd = float(prices[t + 5] / prices[t] - 1.0) if t + 5 < n_days else np.nan
            r = float(np.clip(base_risk[t], -1.0, 1.0))
            rows.append(
                {
                    "timestamp": dt,
                    "symbol": sym,
                    "close": float(prices[t]),
                    "volume": float(qvol[t] / prices[t]),
                    "quote_volume": float(qvol[t]),
                    "raw_vol_20d": float(vol[t]),
                    "fwd_return": fwd,
                    "lex_tfidf_dist": float(np.clip(0.3 + 0.25 * r + rng.normal(0.0, 0.05), 0.0, 1.0)),
                    "lex_jaccard_diff": float(np.clip(0.35 + 0.2 * r, 0.0, 1.0)),
                    "lex_len_delta": float(0.05 * r),
                    "lex_risk_word_delta": float(1.5 * r + rng.normal(0.0, 0.2)),
                    "finbert_pos_prob": float(np.clip(0.5 - 0.2 * r, 0.0, 1.0)),
                    "finbert_neg_prob": float(np.clip(0.3 + 0.2 * r, 0.0, 1.0)),
                    "finbert_net_sent": float(np.clip(-0.4 * r + rng.normal(0.0, 0.1), -1.0, 1.0)),
                    "llm_risk_delta": r,
                    "llm_guidance_tone": float(np.clip(-0.5 * r + rng.normal(0.0, 0.15), -1.0, 1.0)),
                    "llm_novelty": float(np.clip(0.4 + 0.3 * abs(r), 0.0, 1.0)),
                    "llm_confidence": 0.9,
                }
            )
    return pd.DataFrame(rows)


def _mean_components(components: list[pd.Series], index: pd.Index) -> pd.Series:
    if not components:
        return pd.Series(0.0, index=index, dtype=np.float64)
    stacked = pd.concat(components, axis=1)
    return stacked.mean(axis=1).fillna(0.0).astype(np.float64)


class EdgarDiffV1Spec:
    """Zero-parameter signed composite ablation over L1 Lexical, L2 FinBERT, and L3 LLM."""

    exp_id = "edgar_diff_v1"
    market = "stocks"

    def default_configs(self, smoke: bool = False) -> list[ExperimentConfig]:
        if smoke:
            return [
                ExperimentConfig(
                    exp_id=self.exp_id,
                    market=self.market,
                    holdout_start="2025-07-01",
                    purge_bars=5,
                    embargo_bars=5,
                    n_splits=3,
                    rebalance_step=5,
                    top_frac=0.25,
                    fee_bps=2.0,
                    spread_bps=5.0,
                    inverse_vol_col="raw_vol_20d",
                    interval="1d",
                    params={"name": "all_3_layers", "variant": "all_3_layers"},
                )
            ]

        return [
            ExperimentConfig(
                exp_id=self.exp_id,
                market=self.market,
                holdout_start="2025-11-01",
                purge_bars=22,
                embargo_bars=21,
                n_splits=5,
                rebalance_step=21,
                top_frac=0.2,
                fee_bps=2.0,
                spread_bps=5.0,
                inverse_vol_col="raw_vol_20d",
                interval="1d",
                params={"name": variant, "variant": variant},
            )
            for variant in VARIANTS
        ]

    def load_panel(self, config: ExperimentConfig, smoke: bool = False) -> pd.DataFrame:
        if smoke:
            return _build_synthetic_panel()
        path = ARTIFACTS_DIR / f"panel_{config.interval}.parquet"
        if not path.exists():
            raise FileNotFoundError(
                f"Cached panel not found at {path}. Run experiments/edgar_diff_v1/run_pilot.py first."
            )
        panel = pd.read_parquet(path)
        panel = panel.copy()
        panel["timestamp"] = pd.to_datetime(panel["timestamp"], utc=True)
        return panel.sort_values(["timestamp", "symbol"], kind="mergesort").reset_index(drop=True)

    def compute_features(self, panel: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
        """Rank-normalize all present filing-diff scores cross-sectionally per NYSE session."""
        present = [c for c in SCORE_COLS if c in panel.columns]
        if not present:
            out = pd.DataFrame(index=panel.index, dtype=np.float64)
            out[ELIGIBLE_COL] = 0.0
            return out

        has_signal = panel[present].notna().any(axis=1)
        has_vol = panel["raw_vol_20d"].notna() if "raw_vol_20d" in panel.columns else pd.Series(True, index=panel.index)
        eligible = has_signal & has_vol

        raw = panel[present].replace([np.inf, -np.inf], np.nan)
        ranked = _rank_zscore_by_timestamp(raw, panel["timestamp"], eligible)
        ranked[ELIGIBLE_COL] = eligible.astype(np.float64)
        return ranked.reindex(panel.index)

    def _layer_scores(self, X: pd.DataFrame) -> dict[str, pd.Series]:
        layers: dict[str, pd.Series] = {}

        lex_parts: list[pd.Series] = []
        if "lex_tfidf_dist" in X.columns:
            lex_parts.append(-X["lex_tfidf_dist"].fillna(0.0))
        if "lex_risk_word_delta" in X.columns:
            lex_parts.append(-X["lex_risk_word_delta"].fillna(0.0))
        if lex_parts:
            layers["lexical"] = _mean_components(lex_parts, X.index)

        if "finbert_net_sent" in X.columns:
            layers["finbert"] = X["finbert_net_sent"].fillna(0.0).astype(np.float64)

        if "llm_risk_delta" in X.columns:
            layers["llm_risk"] = -X["llm_risk_delta"].fillna(0.0).astype(np.float64)

        if "llm_guidance_tone" in X.columns and "llm_risk_delta" in X.columns:
            # Rank-normalized novelty in [-1, 1] maps to a [0, 1] materiality weight on risk_delta.
            nov = X["llm_novelty"].fillna(0.0) if "llm_novelty" in X.columns else pd.Series(0.0, index=X.index)
            risk_weighted = X["llm_risk_delta"].fillna(0.0) * (0.5 + 0.5 * nov)
            layers["llm_composite"] = (0.5 * X["llm_guidance_tone"].fillna(0.0) - 0.5 * risk_weighted).astype(np.float64)
        elif "llm_risk_delta" in X.columns:
            layers["llm_composite"] = layers["llm_risk"]
        elif "llm_guidance_tone" in X.columns:
            layers["llm_composite"] = X["llm_guidance_tone"].fillna(0.0).astype(np.float64)

        return layers

    def fit_predict(
        self,
        train_X: pd.DataFrame,
        train_y: pd.Series,
        test_X: pd.DataFrame,
        config: ExperimentConfig,
    ) -> pd.Series:
        del train_X, train_y  # Zero-parameter pre-registered signed composites.
        variant = str(config.params.get("variant", config.params.get("name", "all_3_layers")))
        te_elig = (
            test_X[ELIGIBLE_COL].fillna(0.0) > 0.5
            if ELIGIBLE_COL in test_X.columns
            else pd.Series(True, index=test_X.index)
        )
        out = pd.Series(np.nan, index=test_X.index, name="score", dtype=np.float64)
        if not te_elig.any():
            return out

        sub_X = test_X.loc[te_elig]
        layers = self._layer_scores(sub_X)

        if variant == "lexical_only":
            score = layers.get("lexical")
        elif variant == "finbert_only":
            score = layers.get("finbert")
        elif variant == "llm_risk_only":
            score = layers.get("llm_risk")
        elif variant == "llm_composite":
            score = layers.get("llm_composite")
        elif variant == "lexical_finbert":
            parts = [layers[k] for k in ("lexical", "finbert") if k in layers]
            score = _mean_components(parts, sub_X.index) if parts else None
        elif variant == "all_3_layers":
            parts = [layers[k] for k in ("lexical", "finbert", "llm_composite") if k in layers]
            score = _mean_components(parts, sub_X.index) if parts else None
        else:
            raise ValueError(f"Unknown edgar_diff_v1 variant {variant!r}")

        if score is not None:
            out.loc[te_elig] = score.to_numpy(dtype=np.float64)
        return out


def estimate_capacity_impact(
    panel: pd.DataFrame,
    portfolio_notional: float = 100_000.0,
    top_frac: float = 0.2,
    alpha: float = 0.1,
    beta: float = 0.3,
    epsilon: float = 0.00025,
) -> dict[str, float]:
    """Estimate Almgren-Chriss execution impact (bps) across the universe at target notional."""
    required = ("symbol", "close", "quote_volume", "raw_vol_20d")
    if panel.empty or any(c not in panel.columns for c in required):
        return {
            "portfolio_notional": float(portfolio_notional),
            "leg_notional": 0.0,
            "avg_participation_rate": 0.0,
            "max_participation_rate": 0.0,
            "mean_cost_bps": 0.0,
            "p95_cost_bps": 0.0,
            "permanent_bps": 0.0,
            "temporary_bps": 0.0,
            "spread_bps": 0.0,
        }

    valid = panel.loc[
        (panel["close"] > 0.0) & (panel["quote_volume"] > 0.0) & (panel["raw_vol_20d"] > 0.0)
    ].copy()
    if valid.empty:
        return {
            "portfolio_notional": float(portfolio_notional),
            "leg_notional": 0.0,
            "avg_participation_rate": 0.0,
            "max_participation_rate": 0.0,
            "mean_cost_bps": 0.0,
            "p95_cost_bps": 0.0,
            "permanent_bps": 0.0,
            "temporary_bps": 0.0,
            "spread_bps": 0.0,
        }

    n_syms = max(int(valid["symbol"].nunique()), 1)
    k_bucket = max(1, int(np.floor(n_syms * top_frac)))
    leg_notional = float(portfolio_notional) / float(k_bucket)

    sym_stats = valid.groupby("symbol", sort=False).agg(
        price=("close", "median"),
        adv_dollar=("quote_volume", "median"),
        sigma=("raw_vol_20d", "median"),
    )

    parts: list[float] = []
    tot_bps: list[float] = []
    perm_bps: list[float] = []
    temp_bps: list[float] = []
    spr_bps: list[float] = []
    for rec in sym_stats.itertuples(index=False):
        adv_shares = rec.adv_dollar / rec.price
        shares = leg_notional / rec.price
        if adv_shares <= 0.0:
            continue
        cost = almgren_chriss_cost(
            trade_shares=shares,
            price=float(rec.price),
            adv=float(adv_shares),
            sigma=float(rec.sigma),
            alpha=alpha,
            beta=beta,
            epsilon=epsilon,
        )
        parts.append(shares / adv_shares)
        tot_bps.append((cost.total_cost / leg_notional) * 10_000.0)
        perm_bps.append((cost.permanent_impact / leg_notional) * 10_000.0)
        temp_bps.append((cost.temporary_impact / leg_notional) * 10_000.0)
        spr_bps.append((cost.spread_cost / leg_notional) * 10_000.0)

    if not tot_bps:
        return {
            "portfolio_notional": float(portfolio_notional),
            "leg_notional": leg_notional,
            "avg_participation_rate": 0.0,
            "max_participation_rate": 0.0,
            "mean_cost_bps": 0.0,
            "p95_cost_bps": 0.0,
            "permanent_bps": 0.0,
            "temporary_bps": 0.0,
            "spread_bps": 0.0,
        }

    return {
        "portfolio_notional": float(portfolio_notional),
        "leg_notional": leg_notional,
        "avg_participation_rate": float(np.mean(parts)),
        "max_participation_rate": float(np.max(parts)),
        "mean_cost_bps": float(np.mean(tot_bps)),
        "p95_cost_bps": float(np.percentile(tot_bps, 95)),
        "permanent_bps": float(np.mean(perm_bps)),
        "temporary_bps": float(np.mean(temp_bps)),
        "spread_bps": float(np.mean(spr_bps)),
    }


def get_spec() -> EdgarDiffV1Spec:
    return EdgarDiffV1Spec()
