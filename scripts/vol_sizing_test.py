#!/usr/bin/env python3
"""Does volatility-based sizing beat a constant position with the same average exposure?

1. Grid of 12: forecast (realized / EWMA / HAR) x target (median, 0.8 x median) x band (0.05, 0.10).
2. Control per variant and ticker: a constant target through the same simulator and band,
   bisected so its average realized weight matches the variant's within 0.005.
3. Select once on NVDA/AMD/MU bars before 2024-11-21 (highest pooled Sharpe difference vs control).
4. Confirm once, with the chosen variant only, on 10 other tickers over full history.
   NVDA/AMD/MU test bars are reported, not decisive.
5. Pass: pooled Sharpe difference vs control has a 95% block-bootstrap interval above 0, or median
   max drawdown is at least 25% smaller (relative) with the pooled Sharpe difference >= 0.
6. Env cross-check of the winner on the confirmation tickers (reported, not fixed).

Usage:
    .venv/Scripts/python scripts/vol_sizing_test.py
    .venv/Scripts/python scripts/vol_sizing_test.py --selection-only
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from feature_signal_test import COST  # noqa: E402  (fee 10bp + slippage 1bp + half of a 1bp spread)
from src.baselines import BASELINE_COSTS, performance_metrics  # noqa: E402
from src.trading_env import TradingEnv  # noqa: E402
from src.vol_sizing import (  # noqa: E402
    FORECASTS, block_bootstrap_sharpe_diff, control_for_exposure, exposure, held_targets,
    simple_returns, simulate, target_weights,
)

OUT = ROOT / "data" / "audit" / "vol_sizing"
SELECT = ["nvda", "amd", "mu"]
CONFIRM = ["aapl", "amzn", "googl", "intc", "meta", "mrvl", "msft", "riot", "tsla", "tsm"]
CUTOFF = pd.Timestamp("2024-11-21")  # first NVDA/AMD/MU test bar; selection uses bars before it
SCALES = [1.0, 0.8]
BANDS = [0.05, 0.10]
EXPOSURE_TOL = 0.005
DD_IMPROVEMENT = 0.25
N_BOOT, BLOCK, BOOT_SEED = 2000, 21, 0
ENV_BALANCE = 1_000_000.0
ENV_TOL = 0.02


@dataclass(frozen=True)
class Variant:
    forecast: str
    scale: float
    band: float

    @property
    def name(self) -> str:
        return f"{self.forecast}|{self.scale:g}x median|band {self.band:.2f}"


GRID = [Variant(f, s, b) for f in ("realized", "ewma", "har") for s in SCALES for b in BANDS]

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_prices(ticker: str) -> pd.Series:
    """RawClose by Date. The non-stationary cache where it exists (AAPL's stationary one is
    short); MU and RIOT only have the stationary cache."""
    for suffix in ("", "_stationary"):
        path = ROOT / "data" / f"tech_training_data_{ticker}{suffix}.parquet"
        if path.exists():
            df = pd.read_parquet(path, columns=["Date", "RawClose"]).sort_values("Date")
            s = pd.Series(df["RawClose"].to_numpy(float), index=pd.DatetimeIndex(df["Date"]), name=ticker)
            if s.isna().any() or (s <= 0).any() or not s.index.is_unique:
                raise ValueError(f"{path.name}: RawClose has NaN/non-positive values or duplicate dates")
            return s
    raise FileNotFoundError(ticker)


def all_weights(prices: pd.Series) -> Dict[Tuple[str, float], np.ndarray]:
    r = simple_returns(prices.to_numpy())
    out = {}
    for f in ("realized", "ewma", "har"):
        fc = FORECASTS[f](r)
        for s in SCALES:
            out[(f, s)] = target_weights(fc, scale=s)
    return out


def eval_start(weights: Dict[Tuple[str, float], np.ndarray]) -> int:
    """First bar where every variant has a weight, so all variants share one window."""
    return max(int(np.argmax(np.isfinite(w))) for w in weights.values())

# ---------------------------------------------------------------------------
# One variant on one window
# ---------------------------------------------------------------------------

def _returns(equity: np.ndarray, dates: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(equity[1:] / equity[:-1] - 1.0, index=dates[1:])


def run_window(prices: pd.Series, weights: np.ndarray, band: float) -> Dict[str, object]:
    p = prices.to_numpy()
    eq_v, h_v, n_v = simulate(p, weights, band, COST)
    exp_v = exposure(h_v)
    c, h_c = control_for_exposure(p, exp_v, band, COST)
    eq_c, h_c, n_c = simulate(p, np.full(len(p), c), band, COST)
    eq_b, _, _ = simulate(p, np.ones(len(p)), band, COST)
    mv, mc, mb = performance_metrics(eq_v), performance_metrics(eq_c), performance_metrics(eq_b)
    return {
        "start": prices.index[0].date(), "end": prices.index[-1].date(), "bars": len(p),
        "sharpe_var": mv["sharpe"], "sharpe_ctl": mc["sharpe"], "sharpe_diff": mv["sharpe"] - mc["sharpe"],
        "maxdd_var": mv["max_drawdown"], "maxdd_ctl": mc["max_drawdown"],
        "return_var": mv["cumulative_return"], "return_ctl": mc["cumulative_return"],
        "exposure_var": exp_v, "exposure_ctl": exposure(h_c), "control_c": c,
        "trades_var": n_v, "trades_ctl": n_c,
        "sharpe_bh": mb["sharpe"], "maxdd_bh": mb["max_drawdown"], "return_bh": mb["cumulative_return"],
        "_ret_var": _returns(eq_v, prices.index), "_ret_ctl": _returns(eq_c, prices.index),
    }


def _public(row: Dict[str, object]) -> Dict[str, object]:
    return {k: v for k, v in row.items() if not k.startswith("_")}

# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------

def selection(prices: Dict[str, pd.Series], weights: Dict[str, Dict]) -> Tuple[Variant, pd.DataFrame, pd.DataFrame]:
    rows = []
    for v in GRID:
        for t in SELECT:
            p, w = prices[t], weights[t][(v.forecast, v.scale)]
            start = eval_start(weights[t])
            cut = int(np.searchsorted(p.index, CUTOFF))
            res = run_window(p.iloc[start:cut], w[start:cut], v.band)
            rows.append({"variant": v.name, "forecast": v.forecast, "scale": v.scale, "band": v.band, "ticker": t, **_public(res)})
    grid = pd.DataFrame(rows)
    table = (grid.groupby("variant", sort=False)
             .agg(pooled_sharpe_diff=("sharpe_diff", "mean"), mean_sharpe_var=("sharpe_var", "mean"),
                  mean_sharpe_ctl=("sharpe_ctl", "mean"), median_maxdd_var=("maxdd_var", "median"),
                  median_maxdd_ctl=("maxdd_ctl", "median"), mean_exposure=("exposure_var", "mean"))
             .reset_index())
    gaps = grid.assign(gap=(grid["exposure_var"] - grid["exposure_ctl"]).abs()).groupby("variant", sort=False)["gap"].max()
    table["max_exposure_gap"] = table["variant"].map(gaps)
    # First in grid order wins a tie.
    best = table["pooled_sharpe_diff"].idxmax()
    winner = GRID[[v.name for v in GRID].index(table.loc[best, "variant"])]
    return winner, grid, table


def confirmation(winner: Variant, prices: Dict[str, pd.Series], weights: Dict[str, Dict]):
    res = {}
    for t in CONFIRM:
        start = eval_start(weights[t])
        res[t] = run_window(prices[t].iloc[start:], weights[t][(winner.forecast, winner.scale)][start:], winner.band)
    var = {t: r["_ret_var"] for t, r in res.items()}
    ctl = {t: r["_ret_ctl"] for t, r in res.items()}
    point, lo, hi, _ = block_bootstrap_sharpe_diff(var, ctl, block=BLOCK, n_boot=N_BOOT, seed=BOOT_SEED)
    med_dd_var = float(np.median([r["maxdd_var"] for r in res.values()]))
    med_dd_ctl = float(np.median([r["maxdd_ctl"] for r in res.values()]))
    dd_rel = 1.0 - abs(med_dd_var) / abs(med_dd_ctl) if med_dd_ctl else 0.0
    passed_sharpe = lo > 0
    passed_dd = dd_rel >= DD_IMPROVEMENT and point >= 0
    stats = {"pooled_sharpe_diff": point, "ci_lo": lo, "ci_hi": hi, "median_maxdd_var": med_dd_var,
             "median_maxdd_ctl": med_dd_ctl, "maxdd_relative_reduction": dd_rel,
             "pass_sharpe": passed_sharpe, "pass_drawdown": passed_dd,
             "verdict": "PASS" if (passed_sharpe or passed_dd) else "DROP"}
    return res, stats


def test_window_report(winner: Variant, prices: Dict[str, pd.Series], weights: Dict[str, Dict]):
    """NVDA/AMD/MU from the first test bar, flat at the start. Reported, not decisive."""
    res = {}
    for t in SELECT:
        cut = int(np.searchsorted(prices[t].index, CUTOFF))
        res[t] = run_window(prices[t].iloc[cut:], weights[t][(winner.forecast, winner.scale)][cut:], winner.band)
    var = {t: r["_ret_var"] for t, r in res.items()}
    ctl = {t: r["_ret_ctl"] for t, r in res.items()}
    point, lo, hi, _ = block_bootstrap_sharpe_diff(var, ctl, block=BLOCK, n_boot=N_BOOT, seed=BOOT_SEED)
    return res, {"pooled_sharpe_diff": point, "ci_lo": lo, "ci_hi": hi}


def env_crosscheck(winner: Variant, prices: Dict[str, pd.Series], weights: Dict[str, Dict]) -> pd.DataFrame:
    """Feed the simulator's held targets to TradingEnv and compare Sharpe on the same bars."""
    rows = []
    for t in CONFIRM:
        start = eval_start(weights[t])
        p = prices[t].iloc[start:]
        w = weights[t][(winner.forecast, winner.scale)][start:]
        eq_sim, h_sim, n_sim = simulate(p.to_numpy(), w, winner.band, COST)
        held = held_targets(p.to_numpy(), w, winner.band, COST)
        env = TradingEnv(
            pd.DataFrame({"RawClose": p.to_numpy()}), initial_balance=ENV_BALANCE, binary_actions=False,
            long_only=True, execution_mode="next_bar", realistic_execution=True, rebalance_band=0.0,
            market_feature_columns=[], **BASELINE_COSTS,
        )
        env.reset()
        nw, weights_env, trades = [env.pm.initial_balance], [], 0
        done, k = False, 0
        while not done:
            # Env fills step k's action at close k+1; the simulator's position after close k+1
            # is held[k+1]. np.float32 so the env reads it as a continuous weight.
            _, _, term, trunc, info = env.step(np.float32(held[k + 1]))
            trades += int(info["execution_notional"] > 0)
            nw.append(env.pm.net_worth)
            weights_env.append(env.pm.current_weight)
            done, k = term or trunc, k + 1
        # nw[1:] is net worth marked at closes 0..n-2 (the env stops before the last bar);
        # compare with the simulator's equity on the same closes.
        nw_env = np.asarray(nw[1:])
        m_env = performance_metrics(nw_env)
        m_sim = performance_metrics(eq_sim[: len(nw_env)])
        rows.append({"ticker": t, "bars": len(nw_env), "sharpe_sim": m_sim["sharpe"], "sharpe_env": m_env["sharpe"],
                     "gap": m_env["sharpe"] - m_sim["sharpe"], "within_tol": abs(m_env["sharpe"] - m_sim["sharpe"]) <= ENV_TOL,
                     "maxdd_sim": m_sim["max_drawdown"], "maxdd_env": m_env["max_drawdown"],
                     "exposure_sim": float(np.mean(h_sim[: len(nw_env)])), "exposure_env": float(np.mean(weights_env)),
                     "trades_sim": n_sim, "trades_env": trades})
    return pd.DataFrame(rows)

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _md(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out)


def write_summary(winner, table, conf, conf_stats, test_res, test_stats, env_df) -> None:
    show = ["ticker", "start", "end", "bars", "sharpe_var", "sharpe_ctl", "sharpe_diff", "maxdd_var", "maxdd_ctl",
            "exposure_var", "exposure_ctl", "control_c", "trades_var", "sharpe_bh", "maxdd_bh"]
    conf_df = pd.DataFrame([{"ticker": t, **_public(r)} for t, r in conf.items()])[show]
    test_df = pd.DataFrame([{"ticker": t, **_public(r)} for t, r in test_res.items()])[show]
    s = conf_stats
    lines = [
        "# Volatility sizing test", "",
        f"Cost {COST:.5f} per unit turnover. Next-bar fills: the weight decided at close t fills at close t+1. "
        f"Control: constant target through the same simulator and band, average realized weight matched within {EXPOSURE_TOL}. "
        f"Bootstrap: moving blocks of {BLOCK} dates, same dates for every ticker, {N_BOOT} replicates, seed {BOOT_SEED}.", "",
        f"## Selection (NVDA, AMD, MU, bars before {CUTOFF.date()})", "",
        _md(table.sort_values("pooled_sharpe_diff", ascending=False)), "",
        f"**Chosen variant: `{winner.name}`** (highest pooled Sharpe difference vs control).", "",
        "## Confirmation (chosen variant only, full history)", "",
        _md(conf_df), "",
        f"- Pooled Sharpe difference vs control (mean over 10 tickers): **{s['pooled_sharpe_diff']:+.4f}**, "
        f"95% block-bootstrap interval [{s['ci_lo']:+.4f}, {s['ci_hi']:+.4f}]",
        f"- Median max drawdown: variant {s['median_maxdd_var']:.4f} vs control {s['median_maxdd_ctl']:.4f} "
        f"(relative reduction {s['maxdd_relative_reduction']:+.1%}; needs >= {DD_IMPROVEMENT:.0%} with pooled Sharpe difference >= 0)",
        f"- Sharpe criterion (interval above 0): {'met' if s['pass_sharpe'] else 'not met'}. "
        f"Drawdown criterion: {'met' if s['pass_drawdown'] else 'not met'}.", "",
        f"**Verdict: {s['verdict']}**", "",
        f"## NVDA/AMD/MU test bars ({CUTOFF.date()} on, reported, not decisive)", "",
        _md(test_df), "",
        f"Pooled Sharpe difference {test_stats['pooled_sharpe_diff']:+.4f}, interval [{test_stats['ci_lo']:+.4f}, {test_stats['ci_hi']:+.4f}].", "",
        f"## Env cross-check (chosen variant, ${ENV_BALANCE:,.0f}, realistic execution, rebalance_band 0)", "",
        "The env is fed the simulator's held target each bar. Tolerance 0.02 Sharpe. A gap is reported, not fixed.", "",
        _md(env_df), "",
        f"Max |gap| {env_df['gap'].abs().max():.4f}; within tolerance on {int(env_df['within_tol'].sum())} of {len(env_df)} tickers.",
    ]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selection-only", action="store_true", help="Run and print selection only; write nothing.")
    args = ap.parse_args()

    prices = {t: load_prices(t) for t in SELECT + CONFIRM}
    weights = {t: all_weights(p) for t, p in prices.items()}

    winner, grid, table = selection(prices, weights)
    pd.set_option("display.width", 220)
    print(table.sort_values("pooled_sharpe_diff", ascending=False).to_string(index=False))
    print(f"\nChosen variant: {winner.name}")
    bad = grid[(grid["exposure_var"] - grid["exposure_ctl"]).abs() > EXPOSURE_TOL]
    if not bad.empty:
        raise RuntimeError(f"control exposure not matched within {EXPOSURE_TOL}:\n{bad}")
    if args.selection_only:
        return

    conf, conf_stats = confirmation(winner, prices, weights)
    if max(abs(r["exposure_var"] - r["exposure_ctl"]) for r in conf.values()) > EXPOSURE_TOL:
        raise RuntimeError("control exposure not matched within tolerance in confirmation")
    test_res, test_stats = test_window_report(winner, prices, weights)
    env_df = env_crosscheck(winner, prices, weights)

    OUT.mkdir(parents=True, exist_ok=True)
    grid.to_csv(OUT / "grid.csv", index=False)
    conf_rows = [{"set": "confirmation", "ticker": t, **_public(r)} for t, r in conf.items()]
    conf_rows.append({"set": "confirmation", "ticker": "POOLED", **{k: v for k, v in conf_stats.items()}})
    conf_rows += [{"set": "nvda_amd_mu_test (not decisive)", "ticker": t, **_public(r)} for t, r in test_res.items()]
    conf_rows.append({"set": "nvda_amd_mu_test (not decisive)", "ticker": "POOLED", **test_stats})
    pd.DataFrame(conf_rows).assign(variant=winner.name).to_csv(OUT / "confirmation.csv", index=False)
    env_df.to_csv(OUT / "env_crosscheck.csv", index=False)
    write_summary(winner, table, conf, conf_stats, test_res, test_stats, env_df)

    print(pd.DataFrame([{"ticker": t, **_public(r)} for t, r in conf.items()]).to_string(index=False))
    print(conf_stats)
    print(pd.DataFrame([{"ticker": t, **_public(r)} for t, r in test_res.items()]).to_string(index=False))
    print(test_stats)
    print(env_df.to_string(index=False))
    print(f"\nWritten to {OUT}")


if __name__ == "__main__":
    main()
