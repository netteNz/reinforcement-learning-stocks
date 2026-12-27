# Plan: Stage 1 (fix the yardstick) and Stage 2 (volatility sizing)

## Context

The 2026-12-10 state doc concluded that no model times NVDA, AMD or MU, and that results are judged against the wrong yardsticks: hardcoded May baselines in the exit backtest, and "alpha" measured against QQQ instead of holding the stock. NVDA and MU are still `production_ready: true` on old-execution-path results. The features do predict volatility, so the next candidate is volatility-based sizing with no RL.

This implements Stages 1-2 of `NEXT_STEPS_PLAN.md`. Stages 3-4 (Threadripper, news) are out of scope.

Outcome: every exit backtest compares against the stock's own buy-and-hold under the same costs; a keep/demote recommendation for NVDA and MU; a pass/drop verdict on volatility sizing.

## Verified before planning

An Explore pass checked the assumptions. What changed the plan:

- **Buy-and-hold via the env works.** A constant `np.float32(1.0)` on the realistic path reproduces AMD's test figures exactly (Sharpe 1.4152, return +245.3%, max drawdown -45.56%, 1 trade). The old path makes 377 trades and gives 1.403, so the baseline always uses the realistic path.
- **The promoted rows are only in `data/experiment_leaderboard_history.csv`**, which is what `ensemble_config.json` names. NVDA has 10 rows under its label (two per active seed, plus seed 21); MU has 6.
- **`_load_single_model_ensemble` cannot be reused for NVDA:** it does not remap the Mac model paths, takes the last duplicate row, and turns NaN `use_cooldown_obs` into True. NVDA's rows have NaN there.
- **The main leaderboard has no `realistic_execution` or `initial_balance` columns**, so old runs replay with the legacy defaults in `scripts/diagnose_seed_collapse.py` (`LEGACY_ENV_DEFAULTS`: old path, $1,000).
- **The env does not hold a constant fractional weight.** It buys once and lets the position drift (a 0.62 request ended at 0.84), and its 5% debounce can trade against the request. So the vol-sizing comparison runs in a vectorized simulator; the env is a cross-check only.
- **Caches:** all 13 tickers have `RawClose`. AAPL's stationary file is short (2,074 rows), so use its non-stationary file (2,849). RIOT starts in 2018. NVDA/AMD/MU test splits all start 2024-11-21.
- `statsmodels` is not installed; HAR uses `numpy.linalg.lstsq`.

## Stage 1a: computed buy-and-hold baseline

New `src/baselines.py`:

- `performance_metrics(net_worths) -> dict`: Sharpe, max drawdown, cumulative return. Moved from `_compute_metrics` (`scripts/backtest_exit_rules.py:533`), which then calls it, so there is one implementation.
- `buy_and_hold_metrics(df, initial_balance=10_000) -> dict`: runs `TradingEnv(binary_actions=False, long_only=True, execution_mode="next_bar", realistic_execution=True)` with a constant `np.float32(1.0)` and the costs from `_run_one_config` (`:378`: 10 bp fee, 1 bp spread, 1 bp slippage, `trade_penalty=0.05`). No market impact.

Edit `scripts/backtest_exit_rules.py`:

- Delete `BASELINES` (`:78`). `run_ticker` computes buy-and-hold on the test split at the run's balance and passes it to `_check_criteria` (`:607`) and `_write_summary` (`:812`).
- Gates: Sharpe > buy-and-hold; max drawdown no worse than buy-and-hold minus 2 pp; exit rate in [0.02, 0.15] unchanged. The win-rate gate is dropped, because buy-and-hold is a single trade.
- The summary shows the model's own `no_exit` row beside buy-and-hold, keeping "the exit rule helped the model" separate from "the model beats holding".

Edit `scripts/evaluate_exit_backtest.py`:

- Replace `BASELINES` (`:35`) with a call to the helper on the ticker's test split (import `_load_data` and `_split` from `backtest_exit_rules`); `exit_rate` is 0.0.
- Remove the nvda/amd-only ticker check (`:157`). Gates 1, 2 and 5 keep their form.

## Stage 1b: promotion review (read-only)

New `scripts/review_promotions.py --tickers nvda mu`:

- Read `run_label`, `active_seeds` and `leaderboard_csv` from `staging/models/ensemble_config.json`. Replay **every row** under the label, by row index, on the test split.
- Own row-to-kwargs builder: NaN `use_cooldown_obs` becomes False, NaN `min_hold_bars` becomes 0, missing execution columns fall back to `LEGACY_ENV_DEFAULTS`. Resolve model paths with `_resolve_model_path_cross_os` (`src/ensemble.py:17`).
- Reuse `_load_data`, `_split`, `_pick_market_cols`, `_SingleModelEnsemble` and `_run_one_config` from `scripts/backtest_exit_rules.py`.
- Each model runs twice, at its training balance: old path (should reproduce the leaderboard's test Sharpe; the report flags any row that does not) and realistic path (labelled indicative, since inputs shift).
- Per run: share of bars long, executed trades, net Sharpe, return, max drawdown, and buy-and-hold at the same balance.
- Ensemble, two ways: as `_load_ensemble` picks it today (best **test** Sharpe per seed) and picked by **validation** Sharpe. The gap is the selection bias.
- Output `data/audit/promotion_review/{ticker}.csv` and `summary.md` with a keep/demote recommendation. Demote is recommended when the validation-picked ensemble does not beat buy-and-hold, or the runs are long on more than 95% of bars.
- `ensemble_config.json` is not edited.

## Stage 2: volatility sizing

New `src/vol_sizing.py` (pure functions on `RawClose`, no env):

- `forecast_realized(returns, window=20)`, `forecast_ewma(returns, lam=0.94)`, `forecast_har(returns, refit=63)`. HAR regresses next-day squared return on 1/5/22-day mean squared returns, refitted on an expanding window.
- The forecast at bar t uses returns up to t; the weight fills at t+1.
- `target_weights(forecast, target_vol)`: `min(1, target_vol / forecast)`; `target_vol` is an expanding median of past forecasts (252-bar warm-up), optionally scaled by 0.8.
- `simulate(prices, targets, band, cost)`: tracks the realized weight as prices drift and rebalances to the target when the two differ by at least `band`. Cost per unit turnover is `COST` from `scripts/feature_signal_test.py`. Returns the equity curve and realized weights.
- `block_bootstrap_sharpe_diff(...)`: resamples date blocks, the same dates for every ticker.

New `scripts/vol_sizing_test.py`:

- **Grid of 12:** 3 forecasts x 2 targets (median, 0.8x median) x 2 bands (0.05, 0.10).
- **Control:** a constant target through the same simulator and band, set by bisection so its average **realized** weight matches the variant's within 0.005. Buy-and-hold is reported but is not the comparison.
- **Select** on NVDA/AMD/MU bars before 2024-11-21: highest pooled Sharpe difference vs control.
- **Confirm once** on AAPL, AMZN, GOOGL, INTC, META, MRVL, MSFT, RIOT, TSLA, TSM over full history. NVDA/AMD/MU test bars are reported, not decisive.
- **Pass:** the pooled Sharpe difference vs control has a 95% block-bootstrap interval above 0, **or** median max drawdown is at least 25% smaller (relative) with pooled Sharpe no worse. Otherwise drop.
- **Env cross-check** on the winner only: feed the simulator's held targets to `TradingEnv(binary_actions=False, long_only=True, realistic_execution=True, rebalance_band=0.0)` at $1M. Expect Sharpe within 0.02. A larger gap is reported with its cause; the env is not changed to close it.
- Output `data/audit/vol_sizing/`: grid CSV, confirmation CSV, `summary.md`.

## Tests (new)

- `tests/test_baselines.py`: on a synthetic rising series the env buy-and-hold matches the price return net of one trade's cost. On the AMD cache (skipped if absent): Sharpe 1.415 ±0.001, return 2.453 ±0.001, max drawdown -0.4556 ±0.001.
- `tests/test_vol_sizing.py`: changing prices after bar t leaves weights up to t unchanged, for all three forecasts; weights stay in [0, 1]; the control's realized exposure matches the variant's; zero-cost, zero-band simulation of weight 1.0 equals the price series.
- `tests/test_backtest_criteria.py`: `_check_criteria` judges against the baseline passed in; the module has no `BASELINES`.

## Build and delegation

- Branch `feature/vol-sizing-baselines` off `feature/realistic-execution-sweep-flags` (it depends on that unmerged work).
- On approval, copy this plan to `.claude/plans/vol-sizing-and-baselines.md` and hand it to one `general-purpose` subagent with `model: opus` (main session is Fable).
- I review the diff and run the verification myself. Nothing is committed or pushed until asked.
- Untouched: `src/trading_env.py`, `staging/models/ensemble_config.json`, `data/experiment_leaderboard*.csv`, `data/experiment_snapshots/`, `models/`.

## Verification

```powershell
.venv\Scripts\python -m pytest tests/ -q
.venv\Scripts\python scripts/review_promotions.py --tickers nvda mu
.venv\Scripts\python scripts/vol_sizing_test.py
git status --short
```

- The existing 102 tests pass, plus the new ones.
- The AMD seed-21 exit backtest, rerun into a scratch output folder, shows buy-and-hold 1.415 in place of 0.986.
- `git status` shows no change to protected files.

Then report: Stage 1 baselines, the NVDA/MU recommendation and the Stage 2 verdict, before any rig work.

## Risks

- Volatility sizing often cuts drawdown without raising Sharpe; if it fails, the answer for these tickers is buy-and-hold.
- The exit-backtest gates change, so old `backtest_summary.md` files are not comparable with new ones.
- Old-path models replayed on the realistic path see shifted inputs; those numbers cannot decide a demotion alone.
- The env cross-check may miss 0.02: the env's debounce compares against the previous bar's net worth and rounds to whole shares.
- The 10 confirmation tickers are today's large caps, so buy-and-hold is flattering there. The control comparison is unaffected in kind, since both sides hold the same stock.
