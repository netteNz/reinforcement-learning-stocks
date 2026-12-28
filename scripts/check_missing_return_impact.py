#!/usr/bin/env python
"""Measure how much carry v2/v3 dev results depend on coins with no forward return.

`long_short_bucket_metrics` used to drop such coins before ranking, which is look-ahead. This
rescores the unchanged dev configs under several assumptions about the missing returns.

Dev window only: there is deliberately no holdout option, and `leaderboard.csv` / `shards/` are
never written (v2's leaderboard holds the one-shot holdout results).

Usage: python scripts/check_missing_return_impact.py --exp crypto_carry_v2
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.research.contract import ExperimentConfig, ExperimentSpec  # noqa: E402
from src.research.runner import _periods_per_year, evaluate_config  # noqa: E402
from src.research.validation import (  # noqa: E402
    deflated_sharpe_ratio,
    enforce_holdout_vault,
    long_short_bucket_metrics,
)

EXPERIMENTS = ("crypto_carry_v2", "crypto_carry_v3")
# Longer gaps are trading halts (ICP, 109 days), not archive holes: treat as "data ends".
MAX_ARCHIVE_GAP = pd.Timedelta(days=5)
STRESS_MOVE = 0.50
GATE_TRIALS = 6  # Pre-registered N for each experiment.
ALL_CARRY_TRIALS = 27  # v1 (15) + v2 (6) + v3 (6), shown for information only.
KEYS = ["timestamp", "symbol"]


def classify_missing(panel: pd.DataFrame) -> pd.DataFrame:
    """For each dev row without a forward return, give the cause and best-known return."""
    p = panel.sort_values(["symbol", "timestamp"], kind="mergesort")
    grp = p.groupby("symbol", sort=False)
    gap = grp["timestamp"].shift(-1) - p["timestamp"]
    price_ret = grp["close"].shift(-1) / p["close"] - 1.0

    cause = pd.Series("data_ends", index=p.index)
    cause[gap <= MAX_ARCHIVE_GAP] = "archive_gap"
    cause[gap == pd.Timedelta(days=1)] = "funding_missing"
    known = price_ret - p["fwd_funding_1d"].fillna(0.0)
    out = p[KEYS].assign(cause=cause, known_return=known.where(cause != "data_ends"))
    return out.loc[~np.isfinite(p["fwd_return"].astype(float))]


def build_cases(scored: pd.DataFrame, missing: pd.DataFrame, required: list[str]) -> dict[str, pd.DataFrame]:
    """Return one scored panel per assumption about missing forward returns."""
    finite = scored.replace([np.inf, -np.inf], np.nan)
    m = scored[KEYS].merge(missing, on=KEYS, how="left", validate="one_to_one")
    m.index = scored.index
    ends = m["cause"] == "data_ends"

    def filled(end_move: float) -> pd.DataFrame:
        ret = finite["fwd_return"].fillna(m["known_return"]).mask(ends, end_move)
        return scored.assign(fwd_return=ret)

    return {
        "old": finite.dropna(subset=required),
        "flat": scored,
        "best_known": filled(0.0),
        "stress_down": filled(-STRESS_MOVE),
        "stress_up": filled(STRESS_MOVE),
    }


def score(panel: pd.DataFrame, cfg: ExperimentConfig) -> dict[str, float]:
    ppy = _periods_per_year(cfg.interval, cfg.market, cfg.rebalance_step)
    m = long_short_bucket_metrics(
        panel,
        top_frac=cfg.top_frac,
        fee_bps=cfg.fee_bps,
        spread_bps=cfg.spread_bps,
        long_only=cfg.long_only,
        periods_per_year=ppy,
        vol_col=cfg.inverse_vol_col,
        long_block_col=cfg.long_block_col,
        tranche_days=cfg.tranche_days,
        target_vol_ann=cfg.target_vol_ann,
        beta_col=cfg.beta_col,
        beta_hedge_symbol=cfg.beta_hedge_symbol,
        beta_hedge_cap=cfg.beta_hedge_cap,
    )
    for label, n in (("dsr_gate", GATE_TRIALS), ("dsr_all_carry", ALL_CARRY_TRIALS)):
        m[label] = deflated_sharpe_ratio(
            m["net_sharpe"] / ppy**0.5, m["n_periods"], n, m["skew"], m["kurtosis"]
        )
    m["gates_passed"] = int(m["net_sharpe"] > 1.5) + int(m["max_drawdown"] > -0.35) + int(m["dsr_gate"] > 0.95)
    return m


def _load_spec(exp_id: str) -> ExperimentSpec:
    return importlib.import_module(f"experiments.{exp_id}.spec").get_spec()


def run_trial(exp_id: str, idx: int, committed_sr: float) -> list[dict[str, object]]:
    """Rescore one unchanged config under every case (runs in its own process)."""
    spec = _load_spec(exp_id)
    cfg = spec.default_configs()[idx]
    if cfg.rebalance_step != 1:
        raise ValueError("This check only supports rebalance_step=1 configs")
    name = str(cfg.params["name"])
    harness_row, scored = evaluate_config(spec, cfg, unlock_holdout=False)
    dev, _ = enforce_holdout_vault(spec.load_panel(cfg), cfg.holdout_start)
    extra = [c for c in (cfg.inverse_vol_col, cfg.long_block_col, cfg.beta_col) if c]
    cases = build_cases(scored, classify_missing(dev), ["symbol", "score", "fwd_return", *extra])
    rows: list[dict[str, object]] = []
    for case, panel in cases.items():
        res = score(panel, cfg)
        # The comparison is meaningless unless the old behaviour is reproduced exactly.
        if case == "old" and not np.isclose(res["net_sharpe"], committed_sr, rtol=0, atol=1e-9):
            raise RuntimeError(
                f"{name}: 'old' case gives {res['net_sharpe']}, leaderboard has {committed_sr}"
            )
        # The harness default must agree with this script's independently built best-known case.
        if case == "best_known" and not np.isclose(
            res["net_sharpe"], harness_row["net_sharpe"], rtol=0, atol=1e-9
        ):
            raise RuntimeError(
                f"{name}: 'best_known' gives {res['net_sharpe']}, harness gives {harness_row['net_sharpe']}"
            )
        rows.append({"trial": name, "case": case, **res})
    return rows


def run(exp_id: str, workers: int) -> pd.DataFrame:
    committed = pd.read_csv(ROOT_DIR / "experiments" / exp_id / "leaderboard.csv")
    committed_sr = dict(zip(committed["params_json"].map(_trial_name), committed["net_sharpe"]))
    configs = _load_spec(exp_id).default_configs()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(run_trial, exp_id, i, float(committed_sr[str(cfg.params["name"])]))
            for i, cfg in enumerate(configs)
        ]
        return pd.DataFrame([row for f in futures for row in f.result()])


def _trial_name(params_json: str) -> str:
    return str(json.loads(params_json)["name"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", required=True, choices=EXPERIMENTS)
    parser.add_argument("--workers", type=int, default=3, help="Parallel trial processes.")
    args = parser.parse_args()
    exp_id = args.exp
    result = run(exp_id, workers=args.workers)
    out = ROOT_DIR / "experiments" / exp_id / "missing_return_check.csv"
    # Weight sums vary at ~1e-15 with set ordering; round so reruns are byte-identical.
    result.round(10).to_csv(out, index=False)
    cols = ["trial", "case", "net_sharpe", "max_drawdown", "dsr_gate", "dsr_all_carry",
            "gates_passed", "n_missing_fwd_held", "missing_fwd_gross_weight"]
    print(result[cols].to_string(index=False))


if __name__ == "__main__":
    main()
