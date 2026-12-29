"""Binance signal vs Hyperliquid signal, both executed on Hyperliquid (dev window only).

Reproduces the post-hoc cross-venue numbers in REPORT.md section 4, rescores them without the
look-ahead coin selection, then compares both signals on identical coin-days. Descriptive only:
this was never pre-registered. There is deliberately no holdout option.

Usage: python -m experiments.hyperliquid_carry_v1.cross_venue_check
"""

from __future__ import annotations

import argparse
import dataclasses
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from experiments.crypto_carry_v2.spec import LONG_BLOCK_COL, RAW_VOL_COL
from experiments.crypto_carry_v3.spec import BETA_30_COL, HEDGE_SYMBOL, CryptoCarryV3Spec
from experiments.hyperliquid_carry_v1.spec import HyperliquidCarryV1Spec
from src.research.contract import REALIZED_RETURN_COL
from src.research.validation import enforce_holdout_vault, long_short_bucket_metrics

OUT_PATH = Path(__file__).resolve().parent / "cross_venue_check.csv"
HOLDOUT_START = "2025-11-01"
KEYS = ["timestamp", "symbol"]
BN_VARIANTS = ("carry", "carry_basis", "carry_taker")
HL_VARIANTS = ("carry", "carry_basis")  # Hyperliquid has no historical taker-flow data.
COSTS = {"10bp": (2.5, 2.5), "19bp": (4.5, 5.0)}
# Net Sharpe in REPORT.md section 4 at 10 bp round trip.
REPORTED_10BP = {"carry": 1.522, "carry_basis": 1.912, "carry_taker": 2.144}
OLD_REQUIRED = ["score", "fwd_return", RAW_VOL_COL, LONG_BLOCK_COL, BETA_30_COL]


def purge_holdout_priced(panel: pd.DataFrame, full: pd.DataFrame) -> pd.DataFrame:
    """Blank returns whose exit price is a holdout close (the last dev day exits on 2025-11-01)."""
    purged, _ = enforce_holdout_vault(full, HOLDOUT_START, label_horizon_bars=1)
    out = panel.copy()
    for col in ("fwd_return", REALIZED_RETURN_COL):
        out[col] = purged[col].to_numpy()
    return out


def dev_scores(spec: Any, variants: tuple[str, ...]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (dev panel, the same panel purged at the holdout edge, one score column per variant).

    Scores are computed on the venue's own universe. The unpurged panel exists only to reproduce
    the numbers first published in REPORT.md section 4.
    """
    cfg = spec.default_configs()[1]
    full = spec.load_panel(cfg)
    panel, _ = enforce_holdout_vault(full, HOLDOUT_START)
    panel = panel.reset_index(drop=True)
    purged = purge_holdout_priced(panel, full)
    features = spec.compute_features(panel, cfg)
    scores = panel[KEYS].copy()
    no_train = features.iloc[:0]
    for variant in variants:
        v_cfg = dataclasses.replace(cfg, params={"name": variant, "variant": variant})
        scores[variant] = spec.fit_predict(no_train, pd.Series(dtype=float), features, v_cfg)
    return panel, purged, scores


def same_coin_days(hl_panel: pd.DataFrame, hl: pd.DataFrame, bn: pd.DataFrame) -> pd.DataFrame:
    """Let both signals select from the same coin-days, so just the signal differs.

    Rows only one venue can score lose both scores but stay in the panel: a coin still held from
    an earlier tranche must keep earning its real return.
    """
    merged = hl_panel.merge(hl, on=KEYS, validate="one_to_one").merge(
        bn, on=KEYS, suffixes=("_hl", "_bn"), validate="one_to_one"
    )
    both = merged[["carry_hl", "carry_bn"]].notna().all(axis=1)
    score_cols = [c for c in merged.columns if c.startswith("carry")]
    merged[score_cols] = merged[score_cols].where(both)
    return merged


def delay_returns(panel: pd.DataFrame, days: int) -> pd.DataFrame:
    """Book each date's weights against the return `days` rows later (trading that many days late).

    Only the realized return moves; a row whose later bar is not exactly `days` calendar days on
    gets NaN. Vol targeting then sees the shifted returns too, so score these panels with
    `vol_target_lag=days`: the latest `days` of them are not known when the signal is computed.
    """
    out = panel.sort_values(["symbol", "timestamp"], kind="mergesort").reset_index(drop=True)
    by_symbol = out.groupby("symbol", sort=False)
    contiguous = (by_symbol["timestamp"].shift(-days) - out["timestamp"]) == pd.Timedelta(days=days)
    out[REALIZED_RETURN_COL] = by_symbol[REALIZED_RETURN_COL].shift(-days).where(contiguous)
    return out


def score(label: dict[str, str], panel: pd.DataFrame, target_col: str, vol_target_lag: int = 0) -> dict[str, Any]:
    fee, spread = COSTS[label["cost"]]
    m = long_short_bucket_metrics(
        panel, target_col=target_col, top_frac=0.2, fee_bps=fee, spread_bps=spread,
        periods_per_year=365.0, vol_col=RAW_VOL_COL, long_block_col=LONG_BLOCK_COL,
        tranche_days=3, target_vol_ann=0.15, beta_col=BETA_30_COL, beta_hedge_symbol=HEDGE_SYMBOL,
        vol_target_lag=vol_target_lag,
    )
    scored = panel.loc[panel["score"].notna(), "symbol"]
    return {**label, "coin_days": len(scored), "coins": scored.nunique(), **m}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    workers = parser.parse_args().workers

    raw_panel, hl_panel, hl = dev_scores(HyperliquidCarryV1Spec(), HL_VARIANTS)
    _, _, bn = dev_scores(CryptoCarryV3Spec(), BN_VARIANTS)
    raw_overlap = raw_panel.merge(bn, on=KEYS, how="inner", validate="one_to_one")
    overlap = hl_panel.merge(bn, on=KEYS, how="inner", validate="one_to_one")
    matched = same_coin_days(hl_panel, hl, bn).rename(columns={"carry_taker": "carry_taker_bn"})

    jobs: list[tuple[dict[str, str], pd.DataFrame, str, int]] = []
    for v in BN_VARIANTS:
        scored = overlap.assign(score=overlap[v])
        old = raw_overlap.assign(score=raw_overlap[v]).replace([np.inf, -np.inf], np.nan).dropna(subset=OLD_REQUIRED)
        jobs.append(({"case": "as_reported", "signal": "binance", "variant": v, "cost": "10bp"}, old, "fwd_return", 0))
        for cost in COSTS:
            jobs.append(({"case": "fixed", "signal": "binance", "variant": v, "cost": cost}, scored, REALIZED_RETURN_COL, 0))
            for venue, tag in (("binance", "bn"), ("hyperliquid", "hl")):
                if f"{v}_{tag}" in matched.columns:
                    jobs.append((
                        {"case": "same_coin_days", "signal": venue, "variant": v, "cost": cost},
                        matched.assign(score=matched[f"{v}_{tag}"]), REALIZED_RETURN_COL, 0,
                    ))

    # Binance Vision publishes hours after the close, so also price the signal 1 and 2 days late.
    signal = matched.assign(score=matched["carry_taker_bn"])
    for days in (1, 2):
        delayed = delay_returns(signal, days)
        for cost in COSTS:
            jobs.append((
                {"case": f"same_coin_days_delay_{days}d", "signal": "binance", "variant": "carry_taker", "cost": cost},
                delayed, REALIZED_RETURN_COL, days,
            ))

    with ProcessPoolExecutor(max_workers=workers) as pool:
        result = pd.DataFrame(pool.map(score, *zip(*jobs)))
    for row in result.query("case == 'as_reported'").itertuples():
        if abs(row.net_sharpe - REPORTED_10BP[row.variant]) > 6e-4:
            raise RuntimeError(f"{row.variant}: got {row.net_sharpe}, REPORT.md has {REPORTED_10BP[row.variant]}")

    result = result.sort_values(["case", "cost", "variant", "signal"], ignore_index=True)
    result.round(10).to_csv(OUT_PATH, index=False)
    cols = ["case", "cost", "variant", "signal", "coins", "coin_days", "n_periods",
            "gross_sharpe", "net_sharpe", "max_drawdown", "cum_return_net", "n_missing_fwd_held"]
    print(result[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
