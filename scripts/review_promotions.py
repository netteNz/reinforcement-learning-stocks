#!/usr/bin/env python3
"""Read-only review of promoted tickers: replay every leaderboard row under the promoted
run_label and recommend keep or demote against the stock's own buy-and-hold.

Per row (by leaderboard row index, since run_label+seed is ambiguous):
  * old path, training-era window: the env config the row was trained/scored with, on the
    test split of the first TRAINING_ERA_ROWS cache rows. This is the reproduction check
    against the leaderboard's test Sharpe (the caches were extended after training, which
    moved the test split).
  * old path, current test split: same env config, today's test split.
  * realistic path, current test split: _run_one_config's evaluation costs (next_bar fills,
    10 bp fee, 1 bp spread, 1 bp slippage) on realistic_execution. Indicative only: an
    old-path model sees shifted inputs here.

Ensembles over the config's active_seeds, picked per seed by best test Sharpe (what
_load_ensemble does today) and by best validation Sharpe. The gap is selection bias.

Nothing here edits ensemble_config.json or any leaderboard.

Usage:
    .venv/Scripts/python scripts/review_promotions.py --tickers nvda mu
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

warnings.filterwarnings("ignore")

import backtest_exit_rules as ber  # noqa: E402
from backtest_exit_rules import (  # noqa: E402
    NEWS_COLS, _load_data, _pick_market_cols, _run_one_config, _SingleModelEnsemble, _split,
)
from diagnose_seed_collapse import LEGACY_ENV_DEFAULTS, load_model  # noqa: E402
from src.baselines import buy_and_hold_metrics  # noqa: E402
from src.ensemble import SparseEnsemble, _resolve_model_path_cross_os  # noqa: E402
from src.trading_env import TradingEnv  # noqa: E402

ENSEMBLE_CONFIG_PATH = ROOT / "staging" / "models" / "ensemble_config.json"
OUTPUT_DIR = ROOT / "data" / "audit" / "promotion_review"

# Cache length when the promoted rows were trained (May-July 2026): the leaderboard's
# test_trade_count / test_trade_rate gives 427-428 test steps, which is the 85% split of
# 2,849 rows -- the length the non-refreshed caches still have (ending 2026-05-01).
TRAINING_ERA_ROWS = 2849
REPRO_TOL = 0.01  # |replayed - leaderboard| test Sharpe counted as reproduced
LONG_SHARE_MAX = 0.95
ENV_STATE_FEATURES = 5  # balance, shares, current_weight, unrealized_pnl, time_in_position
OHLCV = ["Open", "High", "Low", "Close", "Volume"]

# ---------------------------------------------------------------------------
# Row -> env kwargs
# ---------------------------------------------------------------------------

def _num(row: pd.Series, col: str, default: float) -> float:
    v = row.get(col, np.nan)
    return default if pd.isna(v) else float(v)


def row_obs_kwargs(row: pd.Series) -> Dict[str, Any]:
    """Observation / action-interpretation settings the model was trained with.

    NaN use_cooldown_obs means the column predates the flag (False), not True as
    bool(NaN) would give; NaN min_hold_bars means 0.
    """
    if not bool(_num(row, "binary_actions", 0.0)):
        raise ValueError("_run_one_config only supports binary-action models")
    return {
        "use_cooldown_obs": bool(_num(row, "use_cooldown_obs", 0.0)),
        "binary_actions": True,
        "min_hold_bars": int(_num(row, "min_hold_bars", 0.0)),
    }


def row_old_path_kwargs(row: pd.Series) -> Tuple[Dict[str, Any], bool, float]:
    """(env overrides, realistic_execution, initial_balance) reproducing the row's own scoring env.

    Missing execution columns fall back to LEGACY_ENV_DEFAULTS (old path, $1,000).
    """
    kw = row_obs_kwargs(row)
    kw.update({
        "execution_mode": str(row["execution_mode"]),
        "transaction_cost_rate": float(row["transaction_cost_rate"]),
        "trade_penalty": float(row["trade_penalty"]),
        "spread_bps": _num(row, "spread_bps", 0.0),
        "slippage_bps": _num(row, "slippage_bps", 0.0),
        "max_weight_delta_per_step": _num(row, "max_weight_delta_per_step", 0.0),
        "rebalance_band": _num(row, "rebalance_band", LEGACY_ENV_DEFAULTS["rebalance_band"]),
    })
    realistic = bool(_num(row, "realistic_execution", float(LEGACY_ENV_DEFAULTS["realistic_execution"])))
    balance = _num(row, "initial_balance", LEGACY_ENV_DEFAULTS["initial_balance"])
    return kw, realistic, balance


def training_balance(row: pd.Series) -> float:
    return _num(row, "initial_balance", LEGACY_ENV_DEFAULTS["initial_balance"])

# ---------------------------------------------------------------------------
# Feature layout
# ---------------------------------------------------------------------------

def _env_autodetect_cols(df: pd.DataFrame) -> List[str]:
    """What TradingEnv picks with market_feature_columns=None -- what experiments.py trained on."""
    if all(c in df.columns for c in OHLCV):
        return list(OHLCV)
    return _pick_market_cols(df, use_stationary=True)


def resolve_feature_layout(
    df: pd.DataFrame, use_stationary: bool, model_obs: int, use_cooldown_obs: bool
) -> Tuple[List[str], bool, str]:
    """(market_cols, keep_news, description) whose observation size equals the model's exactly.

    _fit_obs pads/truncates silently, which would cut the account-state features, so a
    mismatch is an error here rather than a quiet corruption.
    """
    news = [c for c in NEWS_COLS if c in df.columns]
    state = ENV_STATE_FEATURES + int(use_cooldown_obs)
    candidates = [
        ("_pick_market_cols", _pick_market_cols(df, use_stationary=use_stationary)),
        ("env auto-detect", _env_autodetect_cols(df)),
    ]
    for name, cols in candidates:
        for keep_news in (True, False):
            size = len(cols) + (len(news) if keep_news else 0) + state
            if size == model_obs:
                desc = f"{name}: {len(cols)} market + {len(news) if keep_news else 0} news + {state} state = {size}"
                return cols, keep_news, desc
    raise ValueError(f"No feature layout matches model observation size {model_obs}")

# ---------------------------------------------------------------------------
# Recording env (for share of bars long and executed trades)
# ---------------------------------------------------------------------------

class _AlwaysLong:
    """Model-free agent that always asks to be long. Run through a row's own env, it shows
    how much of that env's score comes from the execution path rather than the model."""
    models: Dict[int, Any]

    def __init__(self, obs_size: int) -> None:
        self.models = {0: SimpleNamespace(observation_space=SimpleNamespace(shape=(obs_size,)))}

    def ensemble_predict(self, observation: np.ndarray, method: str = "voting", **_: Any) -> Tuple[int, float]:
        return 1, 1.0


class _RecordingEnv(TradingEnv):
    last: Optional["_RecordingEnv"] = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.long_flags: List[bool] = []
        self.executed: List[bool] = []
        self.blocked: List[bool] = []
        _RecordingEnv.last = self

    def step(self, action):  # type: ignore[override]
        out = super().step(action)
        info = out[4]
        self.long_flags.append(self.pm.shares_held > 0)
        self.executed.append(info["execution_notional"] > 0)
        # A long order was due this bar but no shares are held afterwards: e.g. a
        # max_weight_delta_per_step slice worth less than one share on the legacy path,
        # which resets current_weight to 0 and so never accumulates.
        self.blocked.append(info["execution_target_weight"] > 0 and self.pm.shares_held == 0)
        return out


@contextmanager
def _recording() -> Iterator[None]:
    # _run_one_config builds its env from backtest_exit_rules.TradingEnv; swap it for the
    # recording subclass for the duration of one run.
    original = ber.TradingEnv
    ber.TradingEnv = _RecordingEnv
    try:
        yield
    finally:
        ber.TradingEnv = original


def replay(ensemble, method: str, df: pd.DataFrame, market_cols: List[str], obs_kwargs: Dict[str, Any],
           realistic: bool, balance: float) -> Dict[str, Any]:
    with _recording():
        m = _run_one_config(ensemble, method, None, df, market_cols, obs_kwargs=obs_kwargs,
                            initial_balance=balance, realistic_execution=realistic)
    env = _RecordingEnv.last
    return {
        "sharpe": m["sharpe"],
        "cumulative_return": m["cumulative_return"],
        "max_drawdown": m["max_drawdown"],
        "long_share": round(float(np.mean(env.long_flags)), 4),
        "executed_trades": int(np.sum(env.executed)),
        "blocked_entry_bars": int(np.sum(env.blocked)),
    }

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _frames(ticker: str, use_stationary: bool, keep_news: bool) -> Dict[str, pd.DataFrame]:
    df = _load_data(ticker, use_stationary, include_news=False)
    if not keep_news:
        df = df.drop(columns=[c for c in NEWS_COLS if c in df.columns])
    _, test_now = _split(df)
    _, test_era = _split(df.iloc[:TRAINING_ERA_ROWS].reset_index(drop=True))
    return {"current": test_now, "training_era": test_era}


def _span(df: pd.DataFrame) -> str:
    return f"{pd.Timestamp(df['Date'].iloc[0]).date()} to {pd.Timestamp(df['Date'].iloc[-1]).date()} ({len(df)} bars)"

# ---------------------------------------------------------------------------
# Review one ticker
# ---------------------------------------------------------------------------

def _pick_ensemble(rows: pd.DataFrame, seeds: List[int], metric: str, lb_path: Path) -> Tuple[SparseEnsemble, List[int]]:
    """Mirror _load_ensemble: one row per active seed, best `metric` first."""
    pool = rows[rows["seed"].isin(seeds)].sort_values(metric, ascending=False)
    picked = pool.drop_duplicates(subset=["seed"], keep="first")
    ens = SparseEnsemble(str(lb_path), ranking_metric=metric)
    ens.active_seeds_df = picked.copy()
    ens.load_top_n_models(n=len(seeds), seed_filter=seeds)
    return ens, [int(i) for i in picked.index]


def review_ticker(ticker: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    tcfg = cfg[ticker]
    label, seeds = tcfg["run_label"], [int(s) for s in tcfg["active_seeds"]]
    method = tcfg.get("ensemble_method", "voting")
    lb_path = ROOT / tcfg["leaderboard_csv"]
    lb = pd.read_csv(lb_path, low_memory=False)
    rows = lb[(lb["run_label"] == label) & (lb["ticker"].str.lower() == ticker)].copy()
    if rows.empty:
        raise ValueError(f"No rows under run_label {label} in {lb_path}")

    use_stationary = bool(int(rows["use_stationary_features"].iloc[0]))
    print(f"\n=== {ticker.upper()} -- {label}: {len(rows)} rows, active seeds {seeds}, stationary={use_stationary}")

    records: List[Dict[str, Any]] = []
    layout_desc = None
    frames = None
    market_cols: List[str] = []
    for idx, row in rows.iterrows():
        path = _resolve_model_path_cross_os(str(row["model_path"]))
        if path is None:
            raise FileNotFoundError(f"row {idx}: model not found for {row['model_path']}")
        model, is_maskable = load_model(path)
        obs_kw = row_obs_kwargs(row)
        cols, keep_news, desc = resolve_feature_layout(
            _load_data(ticker, use_stationary, False), use_stationary,
            int(model.observation_space.shape[0]), obs_kw["use_cooldown_obs"],
        )
        if layout_desc is None:
            layout_desc, market_cols = desc, cols
            frames = _frames(ticker, use_stationary, keep_news)
        elif desc != layout_desc:
            raise ValueError(f"row {idx}: feature layout {desc} differs from {layout_desc}")

        ens = _SingleModelEnsemble(int(row["seed"]), model, is_maskable)
        old_kw, old_realistic, balance = row_old_path_kwargs(row)
        era = replay(ens, "voting", frames["training_era"], market_cols, old_kw, old_realistic, balance)
        now = replay(ens, "voting", frames["current"], market_cols, old_kw, old_realistic, balance)
        real = replay(ens, "voting", frames["current"], market_cols, obs_kw, True, balance)
        lb_sharpe = float(row["test_sharpe_ratio"])
        rec = {
            "kind": "row", "row_index": int(idx), "seed": int(row["seed"]),
            "active_seed": int(row["seed"]) in seeds, "maskable": is_maskable,
            "initial_balance": balance,
            "leaderboard_test_sharpe": round(lb_sharpe, 4),
            "leaderboard_val_sharpe": round(float(row["val_sharpe_ratio"]), 4),
            "era_old_sharpe": era["sharpe"],
            "reproduced": abs(era["sharpe"] - lb_sharpe) <= REPRO_TOL,
            **{f"old_{k}": v for k, v in now.items()},
            **{f"real_{k}": v for k, v in real.items()},
        }
        records.append(rec)
        print(f"  row {idx:>3} seed {rec['seed']:>2}: lb {lb_sharpe:.4f} | era-old {era['sharpe']:.4f} "
              f"({'ok' if rec['reproduced'] else 'MISMATCH'}) | old {now['sharpe']:.4f} long {now['long_share']:.3f} "
              f"trades {now['executed_trades']} | real {real['sharpe']:.4f} long {real['long_share']:.3f} trades {real['executed_trades']}")

    # Ensembles share one env config; the obs-shaping settings must agree across members.
    ensembles: Dict[str, Dict[str, Any]] = {}
    for name, metric in (("test-picked", "test_sharpe_ratio"), ("val-picked", "val_sharpe_ratio")):
        ens, picked_idx = _pick_ensemble(rows, seeds, metric, lb_path)
        members = rows.loc[picked_idx]
        kws = {json.dumps(row_old_path_kwargs(r)[0], sort_keys=True) for _, r in members.iterrows()}
        if len(kws) != 1:
            raise ValueError(f"{name} ensemble members disagree on env settings: {kws}")
        old_kw, old_realistic, balance = row_old_path_kwargs(members.iloc[0])
        obs_kw = row_obs_kwargs(members.iloc[0])
        old = replay(ens, method, frames["current"], market_cols, old_kw, old_realistic, balance)
        real = replay(ens, method, frames["current"], market_cols, obs_kw, True, balance)
        ensembles[name] = {"rows": picked_idx, "old": old, "real": real, "balance": balance}
        records.append({
            "kind": f"ensemble {name}", "row_index": ";".join(str(i) for i in picked_idx), "seed": ";".join(
                str(int(s)) for s in members["seed"]),
            "initial_balance": balance,
            **{f"old_{k}": v for k, v in old.items()}, **{f"real_{k}": v for k, v in real.items()},
        })
        print(f"  ensemble {name} rows {picked_idx}: old {old['sharpe']:.4f} long {old['long_share']:.3f} "
              f"| real {real['sharpe']:.4f} long {real['long_share']:.3f}")

    old_kw, old_realistic, balance = row_old_path_kwargs(rows.loc[ensembles["val-picked"]["rows"][0]])
    always_long = replay(_AlwaysLong(int(model.observation_space.shape[0])), "voting", frames["current"],
                         market_cols, old_kw, old_realistic, balance)
    records.append({"kind": "always_long_old_path", "initial_balance": balance,
                    **{f"old_{k}": v for k, v in always_long.items()}})
    bh_now = buy_and_hold_metrics(frames["current"], initial_balance=balance)
    bh_era = buy_and_hold_metrics(frames["training_era"], initial_balance=balance)
    records.append({"kind": "buy_and_hold", "initial_balance": balance,
                    "real_sharpe": bh_now["sharpe"], "real_cumulative_return": bh_now["cumulative_return"],
                    "real_max_drawdown": bh_now["max_drawdown"], "real_long_share": 1.0,
                    "real_executed_trades": bh_now["trade_count"], "era_old_sharpe": bh_era["sharpe"]})

    reasons = _demote_reasons(ensembles["val-picked"]["old"], bh_now)
    # Same rule on the realistic path. It cannot decide alone (inputs shift), but a
    # disagreement with the old path is reported next to the recommendation.
    real_reasons = _demote_reasons(ensembles["val-picked"]["real"], bh_now)
    # If orders could not execute, the old-path score measures the execution path as well as
    # the model, so it cannot support a promotion whatever its Sharpe.
    blocked = ensembles["val-picked"]["old"]["blocked_entry_bars"]
    if not reasons and blocked:
        recommendation = "NOT VALIDATED"
        reasons = [f"{blocked} long orders could not execute on the old path; an always-long agent with no model "
                   f"scores {always_long['sharpe']:.3f} there vs {bh_now['sharpe']:.3f} for real buy-and-hold"]
    else:
        recommendation = "DEMOTE" if reasons else "KEEP"
    return {
        "always_long": always_long,
        "ticker": ticker, "label": label, "seeds": seeds, "method": method, "layout": layout_desc,
        "frames": {k: _span(v) for k, v in frames.items()}, "records": records, "ensembles": ensembles,
        "bh_now": bh_now, "bh_era": bh_era, "recommendation": recommendation, "reasons": reasons,
        "real_recommendation": "DEMOTE" if real_reasons else "KEEP", "real_reasons": real_reasons,
    }


def _demote_reasons(run: Dict[str, Any], bh: Dict[str, float]) -> List[str]:
    reasons = []
    if run["sharpe"] <= bh["sharpe"]:
        reasons.append(f"validation-picked ensemble Sharpe {run['sharpe']:.3f} does not beat buy-and-hold {bh['sharpe']:.3f}")
    if run["long_share"] > LONG_SHARE_MAX:
        reasons.append(f"validation-picked ensemble is long on {run['long_share']:.1%} of bars (> {LONG_SHARE_MAX:.0%})")
    return reasons

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _fmt(v: Any) -> str:
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "NO"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def write_summary(results: List[Dict[str, Any]], out_dir: Path) -> Path:
    lines = [
        "# Promotion review", "",
        "Read-only replay of every leaderboard row under each promoted `run_label`. "
        "`ensemble_config.json` was not edited.", "",
        "- **era-old**: the row's own scoring env (old execution path, its execution mode and costs, its balance) on the "
        f"test split of the first {TRAINING_ERA_ROWS} cache rows, the cache length at training time. Reproduction check "
        f"against the leaderboard (tolerance {REPRO_TOL}).",
        "- **old**: same env, today's test split.",
        "- **real**: realistic execution, next-bar fills, 10 bp fee + 1 bp spread + 1 bp slippage + $0.05/trade, no market "
        "impact, today's test split. *Indicative only*: an old-path model sees shifted inputs (realized weight, cash).",
        "- **long**: share of bars ending with shares held. **trades**: bars with an executed order.",
        "- Buy-and-hold: realistic path, same flat costs, at the same balance.",
        "- Ensembles do not pass action masks (as in `backtest_exit_rules`).", "",
    ]
    for r in results:
        t = r["ticker"].upper()
        lines += [f"## {t}: {r['recommendation']}", "",
                  f"Label `{r['label']}`, active seeds {r['seeds']}, method `{r['method']}`. Feature layout: {r['layout']}.",
                  f"Test split today: {r['frames']['current']}. Training-era test split: {r['frames']['training_era']}.", ""]
        lines += ["| Seed | Row | Active | LB test Sharpe | Era-old Sharpe | Reproduced | Old Sharpe | Old long | Old trades "
                  "| Old blocked | Real Sharpe | Real return | Real MaxDD | Real long | Real trades |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for rec in r["records"]:
            if rec["kind"] != "row":
                continue
            lines.append("| " + " | ".join(_fmt(rec[k]) for k in [
                "seed", "row_index", "active_seed", "leaderboard_test_sharpe", "era_old_sharpe", "reproduced",
                "old_sharpe", "old_long_share", "old_executed_trades", "old_blocked_entry_bars", "real_sharpe",
                "real_cumulative_return", "real_max_drawdown", "real_long_share", "real_executed_trades"]) + " |")
        lines += ["", "**Old blocked**: bars where a long order was due but no shares were held afterwards (an entry "
                  "that could not execute, e.g. a `max_weight_delta_per_step` slice worth less than one share on the "
                  "legacy path, which resets the weight to 0 and so never accumulates).", ""]
        bh = r["bh_now"]
        lines += ["| Today's test split | Rows | Old Sharpe | Old return | Old MaxDD | Old long | Old trades | Old blocked "
                  "| Real Sharpe | Real return | Real MaxDD | Real long | Real trades |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for name in ("test-picked", "val-picked"):
            e = r["ensembles"][name]
            o, re_ = e["old"], e["real"]
            lines.append(f"| Ensemble, {name} | {e['rows']} | {o['sharpe']:.4f} | {o['cumulative_return']:.4f} | "
                         f"{o['max_drawdown']:.4f} | {o['long_share']:.3f} | {o['executed_trades']} | {o['blocked_entry_bars']} | "
                         f"{re_['sharpe']:.4f} | {re_['cumulative_return']:.4f} | {re_['max_drawdown']:.4f} | "
                         f"{re_['long_share']:.3f} | {re_['executed_trades']} |")
        a = r["always_long"]
        lines.append(f"| Always long, no model | - | {a['sharpe']:.4f} | {a['cumulative_return']:.4f} | "
                     f"{a['max_drawdown']:.4f} | {a['long_share']:.3f} | {a['executed_trades']} | "
                     f"{a['blocked_entry_bars']} | - | - | - | - | - |")
        lines.append(f"| Buy-and-hold (${r['ensembles']['val-picked']['balance']:,.0f}) | - | - | - | - | - | - | - | "
                     f"{bh['sharpe']:.4f} | {bh['cumulative_return']:.4f} | {bh['max_drawdown']:.4f} | 1.000 | {bh['trade_count']} |")
        lines += ["", f"Buy-and-hold on the training-era test split: Sharpe {r['bh_era']['sharpe']:.4f}.", ""]
        gap = r["ensembles"]["test-picked"]["old"]["sharpe"] - r["ensembles"]["val-picked"]["old"]["sharpe"]
        lines.append(f"Selection bias (test-picked minus val-picked, old path): {gap:+.4f}.")
        bad = [str(rec["row_index"]) for rec in r["records"] if rec["kind"] == "row" and not rec["reproduced"]]
        lines.append(f"Rows not reproducing the leaderboard: {', '.join(bad) if bad else 'none'}.")
        lines += ["", "**Recommendation: " + r["recommendation"] + "**" + (": " + "; ".join(r["reasons"]) if r["reasons"] else
                  ": the validation-picked ensemble beats buy-and-hold and is not always long."), "",
                  f"Rule: demote when the validation-picked ensemble (old path, today's test split) does not beat "
                  f"buy-and-hold, or is long on more than {LONG_SHARE_MAX:.0%} of bars. A pass counts as NOT VALIDATED "
                  "if any of its long orders could not execute (rule added after the first review run).", ""]
        val_blocked = r["ensembles"]["val-picked"]["old"]["blocked_entry_bars"]
        same = (r["real_recommendation"] == "KEEP") == (r["recommendation"] != "DEMOTE")
        lines.append(f"Same rule on the realistic path (indicative, cannot decide alone): {r['real_recommendation']}"
                     + (f" ({'; '.join(r['real_reasons'])})" if r["real_reasons"] else "")
                     + (". Agrees with the old path." if same else ". **Disagrees with the old path.**"))
        if val_blocked:
            lines.append(f"\n**Caveat:** the validation-picked ensemble's old-path run had {val_blocked} bars where a long "
                         "order could not execute, so its old-path result reflects the legacy execution path's "
                         "blocked entries as well as the model's decisions.")
        lines += ["", "---", ""]
    path = out_dir / "summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay promoted models and recommend keep/demote.")
    parser.add_argument("--tickers", nargs="+", default=["nvda", "mu"])
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    args = parser.parse_args()

    cfg = json.loads(ENSEMBLE_CONFIG_PATH.read_text())
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for t in args.tickers:
        r = review_ticker(t.lower(), cfg)
        pd.DataFrame(r["records"]).to_csv(out_dir / f"{t.lower()}.csv", index=False)
        results.append(r)
        print(f"  -> {t.upper()}: {r['recommendation']} {r['reasons']}")
    print(f"\nSummary written to {write_summary(results, out_dir)}")


if __name__ == "__main__":
    main()
