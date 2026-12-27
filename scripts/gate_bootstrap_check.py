"""
Retroactive block-bootstrap check on promoted champions' gate metrics (2026-07-30).

Ported from the sibling crypto repo (coinbase-rl-bot)'s BRANCH_G.md / scripts/momentum_probe.py,
where a naive point-estimate rank-IC (positive in both chronological halves, looked like a real
signal) turned out to be an artifact once corrected for serial correlation via a moving block
bootstrap -- all four cells failed once corrected. That correction is generic: it applies to any
statistic computed by averaging over a serially correlated sequence of observations and treating
the count as if it were an independent sample size.

This repo's 6-gate promotion framework computes exactly that shape of statistic. Gate 1
(actionable accuracy >= 0.525) and Gate 2 (trade win rate >= 0.50) are means over per-bar outcome
series (`is_correct`, `trade_win` in src/signal_analytics.py) that are NOT independent draws: a
policy that holds a position for several consecutive bars (min_hold_bars, or longer if it just
doesn't flip) produces a run of outcomes driven by the same underlying price move, not N
independent bets. The gates were never checked for this. This script does that check, retroactively,
for the champions actually marked production_ready in staging/models/ensemble_config.json --
which is not the same set CLAUDE.md's "Promoted Tickers" table lists (see printed discrepancy
below; AMD is UN-PROMOTED per the canonical config despite CLAUDE.md still calling it Promoted).

Block length is estimated empirically per ticker as the mean run-length of consecutive identical
`action` values in the actual test-period signal sequence -- i.e. the real observed typical
holding period, not a config value like min_hold_bars (which is frequently 1 / non-binding here).
This mirrors Branch G's principle (block length matched to the actual mechanism generating
correlation) without assuming G's specific mechanism (overlapping lookback windows) applies here.

Usage:
    .venv/Scripts/python.exe scripts/gate_bootstrap_check.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.market_data import get_tech_training_data  # noqa: E402
from src.signal_analytics import (  # noqa: E402
    _align_features_to_model,
    compute_metrics,
    enrich_with_truth_labels,
)
from src.ensemble import SparseEnsemble  # noqa: E402
from src.trading_agent import EnsembleAgent  # noqa: E402
from src.trading_env import TradingEnv  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parent.parent
ENSEMBLE_CONFIG_PATH = ROOT_DIR / "staging" / "models" / "ensemble_config.json"

# Gate thresholds from CLAUDE.md's 6-Gate Promotion Framework table.
GATE_1_ACTIONABLE_ACCURACY = 0.525
GATE_2_TRADE_WIN_RATE = 0.50

TRAIN_RATIO_DEFAULT = 0.70
VAL_RATIO_DEFAULT = 0.15

N_BOOT = 2000
BOOTSTRAP_CI = 0.95
BOOTSTRAP_SEED = 13


def split_walk_forward_test(df: pd.DataFrame, train_ratio: float, val_ratio: float) -> pd.DataFrame:
    """Same chronological split as src/experiments.py::_split_walk_forward, test slice only."""
    ordered = df.sort_values("Date").reset_index(drop=True)
    n = len(ordered)
    train_end = max(int(n * train_ratio), 10)
    val_end = max(train_end + int(n * val_ratio), train_end + 5)
    val_end = min(val_end, n - 5)
    return ordered.iloc[val_end:].reset_index(drop=True)


def simulate_ensemble_signals_explicit(
    test_df: pd.DataFrame, ticker: str, leaderboard_csv: Path, run_label: str, active_seeds: list[int],
) -> pd.DataFrame:
    """Same body as src/signal_analytics.py::simulate_ensemble_signals, but with explicit
    seed_filter/run_label_filter on load_top_n_models -- that function's own call omits both,
    so it ranks by test_sharpe_ratio across the ENTIRE leaderboard file (every ticker/run_label
    mixed together) rather than the specific production run. Explicit filters here guarantee
    we're evaluating the actual models named in ensemble_config.json, not whatever the sharpe
    ranking happens to prefer across unrelated rows."""
    ensemble = SparseEnsemble(str(leaderboard_csv))
    n_loaded = ensemble.load_top_n_models(n=len(active_seeds), seed_filter=active_seeds, run_label_filter=run_label)
    if n_loaded == 0:
        raise RuntimeError(f"No models loaded for {ticker} (run_label={run_label}, seeds={active_seeds}).")
    loaded_seeds = sorted(int(s) for s in ensemble.models.keys())
    print(f"  loaded seeds: {loaded_seeds} (requested: {sorted(active_seeds)})")

    agent = EnsembleAgent(ensemble, str(ENSEMBLE_CONFIG_PATH), ticker)
    min_hold = 0
    if ensemble.top_models_info:
        min_hold = int(ensemble.top_models_info[0].get("min_hold_bars", 0))

    expected_dim = agent.expected_obs_shape[0]
    aligned_df, include_pos, market_cols = _align_features_to_model(test_df.copy(), expected_obs_dim=expected_dim)

    env = TradingEnv(
        aligned_df, binary_actions=True, include_position_in_observation=include_pos,
        market_feature_columns=market_cols, min_hold_bars=min_hold,
    )
    news_cols = env.active_news_columns

    obs_env, _ = env.reset()
    agent.reset()

    rows = []
    done = False
    while not done:
        step_idx = env.current_step
        row = aligned_df.iloc[step_idx]

        market_feat = row[market_cols].values.astype(np.float32)
        news_feat = row[news_cols].values.astype(np.float32) if news_cols else np.array([], dtype=np.float32)

        pm = env.pm
        cur_price = max(float(row[env.price_column]), 1e-8)
        unrealized_pnl = 0.0
        if pm.entry_price > 0:
            ratio = cur_price / pm.entry_price
            unrealized_pnl = ratio - 1.0 if pm.shares_held > 0 else 1.0 - ratio

        account_state = np.array(
            [pm.balance, pm.shares_held, pm.current_weight, unrealized_pnl, float(pm.time_in_position)],
            dtype=np.float32,
        )

        action, confidence, _ = agent.step(market_feat, news_feat, account_state, current_price=cur_price)
        raw_for_env = np.array([1.0 if action == 1 else -1.0], dtype=np.float32)
        _, reward, terminated, truncated, info = env.step(raw_for_env)
        done = terminated or truncated

        date_value = row["Date"] if "Date" in row else step_idx
        rows.append({
            "step": step_idx,
            "date": pd.to_datetime(date_value) if "Date" in test_df.columns else date_value,
            "price": cur_price,
            "action": action,
        })

    result = pd.DataFrame(rows)
    result["next_price"] = result["price"].shift(-1)
    result["future_return"] = (result["next_price"] / result["price"]) - 1.0
    result["future_return"] = result["future_return"].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return result


def empirical_block_length(action_series: pd.Series) -> int:
    """Mean run-length of consecutive identical actions -- the actual observed typical holding
    period, used as the block-bootstrap block length. This is the real mechanism producing serial
    correlation in trade_win/is_correct here (a held position's daily outcomes share the same
    underlying price move), analogous to how Branch G's block length was tied to lookback-window
    overlap span rather than assumed."""
    values = action_series.to_numpy()
    if len(values) == 0:
        return 1
    run_lengths = []
    current_len = 1
    for i in range(1, len(values)):
        if values[i] == values[i - 1]:
            current_len += 1
        else:
            run_lengths.append(current_len)
            current_len = 1
    run_lengths.append(current_len)
    return max(1, round(float(np.mean(run_lengths))))


def block_bootstrap_mean_ci(values: np.ndarray, block_length: int, n_boot: int, ci: float,
                             rng: np.random.Generator) -> dict:
    """Moving block bootstrap (Kunsch 1989) -- identical method to
    coinbase-rl-bot/scripts/momentum_probe.py::block_bootstrap_mean_ci."""
    n = len(values)
    if n == 0 or block_length <= 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_le_threshold": float("nan")}
    block_length = min(block_length, n)
    n_blocks_needed = int(np.ceil(n / block_length))
    max_start = n - block_length
    boot_means = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, max_start + 1, size=n_blocks_needed)
        sample = np.concatenate([values[s:s + block_length] for s in starts])[:n]
        boot_means[b] = sample.mean()
    alpha = 1.0 - ci
    ci_low, ci_high = np.quantile(boot_means, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(values.mean()), "ci_low": float(ci_low), "ci_high": float(ci_high), "boot_means": boot_means}


def check_ticker(ticker: str, cfg: dict) -> None:
    print(f"\n{'=' * 70}\n{ticker.upper()} -- production_ready={cfg.get('production_ready')}\n{'=' * 70}")
    if cfg.get("production_ready") is not True:
        print(f"  SKIPPED: not marked production_ready=true in ensemble_config.json "
              f"(value: {cfg.get('production_ready')!r}). Notes: {cfg.get('notes', '(none)')}")
        return

    run_label = cfg["run_label"]
    active_seeds = list(cfg["active_seeds"])
    leaderboard_csv = ROOT_DIR / cfg["leaderboard_csv"]
    use_stationary = bool(cfg.get("use_stationary_features", False))

    df = get_tech_training_data(tickers=[ticker.upper()], include_news=True, use_stationary_features=use_stationary)
    test_df = split_walk_forward_test(df, TRAIN_RATIO_DEFAULT, VAL_RATIO_DEFAULT)
    print(f"  test period: {test_df['Date'].min()} .. {test_df['Date'].max()} ({len(test_df)} bars)")

    signal_df = simulate_ensemble_signals_explicit(test_df, ticker, leaderboard_csv, run_label, active_seeds)
    enriched = enrich_with_truth_labels(signal_df, threshold=0.002, horizon_steps=1)
    metrics = compute_metrics(enriched)

    block_length = empirical_block_length(enriched["action"])
    print(f"  point estimates: actionable_accuracy={metrics.actionable_accuracy:.4f} "
          f"(n={metrics.actionable_support}), trade_win_rate={metrics.trade_win_rate:.4f} "
          f"(n={metrics.trade_count}), mean_trade_edge={metrics.mean_trade_edge:.5f}")
    print(f"  empirical block length (mean action run-length): {block_length} bars")

    rng = np.random.default_rng(BOOTSTRAP_SEED)

    trades = enriched[enriched["action"].isin([1, 2])]
    if len(trades) >= 5:
        win_series = trades["trade_win"].astype(float).to_numpy()
        win_bb = block_bootstrap_mean_ci(win_series, block_length, N_BOOT, BOOTSTRAP_CI, rng)
        gate2_clears = win_bb["ci_low"] > GATE_2_TRADE_WIN_RATE
        print(f"  Gate 2 (trade_win_rate >= {GATE_2_TRADE_WIN_RATE}): point={win_bb['mean']:.4f}, "
              f"{BOOTSTRAP_CI:.0%} CI=[{win_bb['ci_low']:.4f}, {win_bb['ci_high']:.4f}] -> "
              f"{'CLEARS' if gate2_clears else 'DOES NOT CLEAR'} corrected bar")
    else:
        print(f"  Gate 2: skipped, only {len(trades)} trades (too few for a meaningful bootstrap)")

    actionable_true = enriched["true_signal"].isin([1, 2])
    actionable_pred = enriched["action"].isin([1, 2])
    actionable_rows = enriched[actionable_true & actionable_pred]
    if len(actionable_rows) >= 5:
        acc_series = (actionable_rows["action"] == actionable_rows["true_signal"]).astype(float).to_numpy()
        acc_bb = block_bootstrap_mean_ci(acc_series, block_length, N_BOOT, BOOTSTRAP_CI, rng)
        gate1_clears = acc_bb["ci_low"] > GATE_1_ACTIONABLE_ACCURACY
        print(f"  Gate 1 (actionable_accuracy >= {GATE_1_ACTIONABLE_ACCURACY}): point={acc_bb['mean']:.4f}, "
              f"{BOOTSTRAP_CI:.0%} CI=[{acc_bb['ci_low']:.4f}, {acc_bb['ci_high']:.4f}] -> "
              f"{'CLEARS' if gate1_clears else 'DOES NOT CLEAR'} corrected bar")
    else:
        print(f"  Gate 1: skipped, only {len(actionable_rows)} actionable rows")


def main():
    with open(ENSEMBLE_CONFIG_PATH) as f:
        config = json.load(f)

    print("Promotion status per staging/models/ensemble_config.json (canonical source per CLAUDE.md)"
          " vs CLAUDE.md's 'Promoted Tickers' table:")
    print("  CLAUDE.md table claims: NVDA Promoted, AMD Promoted, MU Promoted (only these three listed).")
    for ticker, cfg in config.items():
        print(f"    {ticker.upper()}: production_ready={cfg.get('production_ready')!r}, "
              f"active_seeds={cfg.get('active_seeds')}, run_label={cfg.get('run_label')!r}")
    print()

    for ticker in ["nvda", "amd", "mu", "amzn", "googl", "aapl"]:
        if ticker in config:
            try:
                check_ticker(ticker, config[ticker])
            except Exception as exc:
                print(f"  ERROR checking {ticker.upper()}: {exc!r} -- skipping, see traceback below")
                import traceback
                traceback.print_exc()


if __name__ == "__main__":
    main()
