# Proposed sweep: net-of-cost performance under realistic execution (AMD first)

## Context

You asked for a new tuning goal and a sweep to test it, grounded in the recently modified docs (`sessions/session-2026-08-08-…md`, `ALMGREN-CHRISS.md`, `CONTEXT_MAP.md`, `PROJECT_STATE.md` addenda) and the uncommitted work from 2026-08-27.

Every sweep so far has tuned for the six gates on a cost-blind reward and a legacy execution path. The proposal is to change the goal to **test Sharpe net of cost, relative to the ticker's own buy-and-hold, under `realistic_execution`**. The current numbers cannot answer that question, and a sweep cannot run it today without a small prerequisite change.

Sources: an Explore agent (reward/cost code locations), a general-purpose agent (leaderboard statistics, computed with pandas over 520 rows), and a second Explore agent that checked the assumptions below with read-only simulations. I checked the August run configs and the exit-backtest CSVs myself; the rest is as the agents reported it.

## Analysis

**1. Cost has never been a training variable, and in `sharpe` mode the reward cannot see it.**
- Across 520 rows, `transaction_cost_rate` is always 0.001 and `spread_bps`/`slippage_bps` are always 0.
- All rows use `reward_mode=sharpe` with `reward_pnl_scale=0`. The base reward is built from `exposure_weight * realized_return` (price return), so fees never enter it (`src/trading_env.py:213-230`).
- NVDA and AMD champion configs also set `reward_ignore_transaction_cost=1`.
- The only cost channels left are the drawdown penalty and the balance observation.
- The action bonus is 0.02 per executed trade. A 0.1% fee is 0.001 in return units, so the reward pays about 20x the fee for trading.

**2. The legacy execution path churns, and every historical row ran on it.**
- With the flag off, a constant-long agent re-solves its share count every bar and trades on integer-share drift (`src/trading_env.py:70,91`).
- Measured on the NVDA test split, always long: 185 executed trades at $1k and 366 at $10k, versus 1 with `realistic_execution=True`.
- Cost of that churn: 4.17% of capital at $1k, 1.78% at $10k.
- The churn also collects the action bonus. MU seed 3 shows `test_trade_rate` 1.0 with trades executed on about 38% of bars.
- `src/experiments.py` never passes `initial_balance`, so all leaderboard rows ran at the env default of $1,000. The exit backtest uses $10,000.

**3. The metrics do not measure what the gates assume.**
- `test_trade_rate` is the share of bars spent long, not executed trades (`src/signal_analytics.py:427-429`).
- No leaderboard column records executed trades, turnover, or cost paid. `test_reward_turnover_penalty_mean` is always 0 because the simulate rows never store it (`src/experiments.py:174-189,220`).
- Gate 3 alpha is cumulative return minus QQQ. For AMD and MU it mostly measures the ticker beating QQQ.
- `use_action_masking` and `n_envs` are not recorded, although masking appears to be the switch between collapse and trading in the August AMD runs.

**4. Results are bimodal.**
- 97 of 121 multi-seed configs collapsed to cash on every seed; 21 are mixed; 3 never collapsed.
- 9 of 520 rows pass all six gates: 8 NVDA, 1 AMD (seed 7 of `amd-low-friction-minhold1-8updates-0808`). No MU row passes Gate 5.
- AMD 0808: 5 of 5 seeds trade, test Sharpe 1.39–1.70, but four seeds are long 98–100% of bars. Three runs are bit-identical.
- `ent_coef`, turnover penalty and 20k-vs-40k timesteps showed no effect in controlled contrasts.

**5. The one net-of-friction data point is not interpretable.**
- NVDA ensemble, `no_exit`, AC impact on: test Sharpe -0.268, cumulative return -0.096 (`data/audit/exit_backtest/nvda_test_result.csv`), against about 1.5 on the leaderboard.
- That run was on the legacy path, at 10x the training balance, in ensemble mode with `min_hold_bars=0` and no weight cap, and has no matched run without impact.
- Its `trade_count` of 52 counts round trips, so drift orders are hidden.

**6. Old checkpoints cannot simply be re-scored with the flag on.**
- Observation shape is unchanged, but the distribution shifts: the cooldown bit is on in 42% of bars on the legacy path and 0.2% with the flag on; balance and `current_weight` also move.
- So the net-of-cost question needs retraining, not re-evaluation.

**7. Two defects block a realistic-execution sweep.**
- `realistic_execution`, `rebalance_band`, `initial_balance` and the AC kwargs are not exposed in `src/experiments.py`.
- Deadlock on the flag-on path: `_last_target_weight` is updated even when the order floors to 0 shares (`src/trading_env.py:85-89`). With NVDA at $1k and cap 0.1 the agent never enters (0 trades measured, 79 on legacy).

## Alternatives considered

| Option | Why not first |
|---|---|
| **Exit-rule sweep over AMD's 5 recovered seeds** (no training) | Cheapest, and on the 8/8 next-steps list. But the backtest runs the legacy path and counts round trips, so its costs carry the same churn artifact. Worth running after the prerequisites land. |
| **AMD overtrading: turnover/hold penalty sweep** | Turnover 0.01 vs 0.05 had no effect in four labels; MU was unresponsive across four penalty sweeps. "Overtrading" here means bars long, not orders. Likely to repeat finished work. |
| **AC Phase C: sweep `impact_alpha`/`impact_beta` in training** | Coefficients are uncalibrated placeholders, participation is a few shares against ADV, and the `sharpe` reward cannot see the cost. Keep AC as an evaluation-only overlay for now. |
| **Drawdown-penalty sweep** (the open "Hypothesis 2") | It is the one cost channel the reward has, so it is a good follow-up axis. Adding it now would make the grid 3-way with 5 seeds per cell. |
| **MU seed 3 collapse** | A diagnosis task (telemetry rerun), not a tuning goal. |
| **NVDA first** | It is the only promoted ticker, but its 0.1 weight cap hits the deadlock and ramp behaviour. Port the winning cell to NVDA once the AMD result is in. |

## Proposed experiment

### Stage 0: prerequisites (code change, needs your sign-off)

This touches the env and the leaderboard schema, so it is past the trivial threshold.

- `src/trading_env.py:85-89`: update `_last_target_weight` only when shares actually fill. Add a regression test to `tests/test_execution_invariants.py`.
- `src/experiments.py`:
  - argparse (~937-952): `--realistic-execution`, `--rebalance-band`, `--initial-balance`.
  - `env_kwargs` (639-657): pass them through.
  - results row (810-845) and `config_keys` (312-345): record them, plus `use_action_masking` and `n_envs`.
  - simulate rows (174-189): store `execution_notional`, `execution_fee`, `execution_trade_penalty`, `execution_price_impact_cost`, `reward_turnover_penalty`; summarize into `test_executed_trade_count` and `test_cost_paid_frac`.
- `scripts/diagnose_seed_collapse.py:33-92`: add the new columns; switch `build_env_kwargs` to `row.get` with legacy defaults so old rows still load.
- `scripts/backtest_exit_rules.py` (`_run_one_config` 372-385, `obs_kwargs` 324-328, CLI 912-927): accept and pass `realistic_execution`.
- Defaults stay off, so the 502 historical rows remain reproducible.
- AC training flags are left out (Phase C stays deferred).

**Execution of Stage 0:**
- Copy this plan to `.claude/plans/amd-netcost-sweep.md` in the repo.
- Branch first (`feature/realistic-execution-sweep-flags`); nothing is committed to `main`.
- Build is delegated to one named subagent with the plan path. Model follows the routing rule: `model: opus` while the main session is on Fable, `model: sonnet` if it is on Opus.
- I review the diff, run pytest and the smoke run myself, then report.

### HARD STOP before the sweep

Approving this plan approves Stage 0 only. After Stage 0 I report the diff summary, test output, smoke-run result and the exact Stage 1 commands, then wait. No training run from Stage 1 or backtest from Stage 2 starts without an explicit go in chat. The 2k-timestep smoke run in Verification is part of Stage 0 and is the only training that runs before the stop.

### Stage 1: the sweep (AMD, 2x2 factorial, 5 seeds, 20 runs)

Base config is `amd-low-friction-minhold1-8updates-0808`: MaskablePPO, binary actions, stationary features, cooldown obs, `min_hold_bars=1`, `n_envs=4`, 60k timesteps, `ent_coef=0.05`, hold penalty 0.01, drawdown penalty 0.1, turnover penalty 0.0, no weight cap.

Fixed for all cells: `--realistic-execution`, `--initial-balance 10000`, `--execution-mode next_bar`, fee 0.001, `--spread-bps 1 --slippage-bps 1` (the backtest's friction), seeds 3,7,13,21,42, `--phase1-telemetry`.

| Cell | Action bonus | Cost visible to reward |
|---|---|---|
| A (control) | 0.02 | No: `--reward-ignore-transaction-cost`, `--reward-pnl-scale 0` |
| B | 0.0 | No |
| C | 0.02 | Yes: `--no-reward-ignore-transaction-cost`, `--reward-pnl-scale 1.0` |
| D | 0.0 | Yes |

- Action bonus is a list axis, so this is two invocations (cost-blind, cost-visible), each with `--reward-action-bonus-scale 0.0,0.02`.
- Outputs go to isolated paths via `--leaderboard-path`, `--reward-leaderboard-path`, `--summary-path` under `data/sweeps/amd-netcost-1209/`. The 8/8 session overwrote production files by omitting these.
- Run labels: `amd-netcost-blind-1209`, `amd-netcost-visible-1209`.

What each contrast answers:
- **A vs the existing 0808 rows:** how much of the 0808 result was the legacy churn (execution path and balance both change, so this is indicative only).
- **A vs B:** whether the action bonus is what holds the policy out of cash once drift trades stop paying it.
- **A vs C, B vs D:** whether a cost-visible reward changes order count and net Sharpe.

### Metrics and decision rule

- **Primary:** `test_sharpe_ratio` (net-worth based, so net of cost) minus `test_benchmark_sharpe_ratio`, per seed.
- **Secondary:** executed trades, cost paid as a fraction of capital, bars-long rate, max drawdown, collapse count, and entropy / P(long) from telemetry.
- **Promote a cell to a follow-up** (drawdown-penalty axis, then NVDA) if at least 3 of 5 seeds neither collapse nor sit long over 95% of bars, and median net Sharpe is at or above buy-and-hold.
- **Otherwise** treat it as evidence that reward shaping cannot teach exits on a one-trend history, and move to the entry-only PPO plus `ExitManager` route with the exit-rule sweep above.
- Five seeds per cell is thin. Read a cell as better only when the seed ranges separate.

### Stage 2: evaluation overlay (no training)

Run `scripts/backtest_exit_rules.py --model-seed … --model-run-label …` on each non-collapsed model with `--realistic-execution`, once with `--no-ac-impact` and once with AC at 0.1/0.1. That gives the matched impact-on/off pair that does not exist today.

## Verification

- `.venv/Scripts/python -m pytest tests/ -v`, including the new deadlock regression test and the existing flag-off invariants.
- Smoke run: one seed, 2k timesteps, with the new flags and isolated output paths. Check that the new columns are populated and `git status` shows no change to `data/experiment_leaderboard*.csv` or `data/experiment_summary.json`.
- Sanity check on the new metric: a constant-long replay at $10k reports exactly 1 executed trade.
- `scripts/diagnose_seed_collapse.py` still loads a pre-change row (for example AMD 0808 seed 7).
- After the sweep: `scripts/evaluate_sweep.py` per label without `--promote`. `staging/models/ensemble_config.json` is not touched.

## Open risks

- The working tree has a large uncommitted batch (AC wiring, `realistic_execution`, backtest override). Stage 0 builds on it, so it should go on a branch and be committed first; `main` is the current branch.
- `--reward-pnl-scale 1.0` is a first guess. Per-bar returns are around 0.01, so the term may still be small next to the rolling-Sharpe base. If C and D match A and B, the next step is a larger scale, not a conclusion.
- With `realistic_execution` on, `current_weight` is realized exposure and drifts every bar, so any non-zero turnover penalty fires without a trade. The sweep keeps it at 0.0 for that reason.
- NVDA's promoted metrics were produced on the legacy path with a 0.1 cap at $1k, where one share cost more than the cap allows on almost every test bar. Its leaderboard position reflects requested weight. This sweep does not resolve that; it is the reason NVDA is the follow-up.
- `CLAUDE.md` reward defaults and the promoted-tickers table disagree with the code and with `ensemble_config.json`. Not fixed here.
