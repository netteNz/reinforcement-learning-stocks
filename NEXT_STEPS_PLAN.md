# Plan: execute "Next steps" from the 2026-12-10 state doc, using the Threadripper rig

Covers the Next steps section of `sessions/session-2026-12-10-current-state.md`. Replaces the finished AMD sweep plan (kept in `.claude/plans/amd-netcost-sweep.md`).

## Context

AMD models lose to holding, and the current features show no usable return signal. Compute did not cause that, so the rig must not be spent on more PPO. Its value is **statistical power**: more tickers and properly refitted nulls, so a weak signal (IC 0.02-0.05) that three tickers could not resolve becomes visible or is ruled out.

| Hardware | Use | Not for |
|---|---|---|
| Threadripper 39xx (24-64 cores) | One process per ticker/model/null draw, one BLAS thread each | Faster PPO |
| 256 GB RAM | Whole ticker panel in memory per worker | - |
| 3090 Ti (24 GB) | Stage 4 only: local LLM scoring of dated news | MLP policies (small; CPU is the better fit) |
| 3080 (10 GB) | Stage 4 only: a separate small job | Pooling with the 3090 Ti; unequal cards |

The current machine (16 threads, RTX 5070 Ti) runs Stages 1-2. The rig is needed from Stage 3.

**Assumptions:** rig OS and exact CPU unknown; only "39xx" is given. Worker count is detected, not hardcoded.

## Stage 1: fix the yardstick (this machine, no training)

**Baselines.** Replace hardcoded `BASELINES` in `scripts/backtest_exit_rules.py:78` (used at ~615 and ~819) with buy-and-hold computed on the same split, balance and costs by running the env with a constant long weight. `scripts/evaluate_exit_backtest.py:35` has a duplicate; use the same helper. Do not reuse `signal_analytics.calculate_buy_and_hold`: it reads `Close`, while the env prefers `RawClose`.

**Promotion review: NVDA and MU.** New `scripts/review_promotions.py`, read-only. Replay **every** run of the promoted label, with training settings, on old and realistic execution. Report bars long, net Sharpe, and the stock's own buy-and-hold. Realistic-path numbers for old models are indicative only, because their inputs shift.

Already known, and the reason to do this first:
- `_load_ensemble` picks each seed's best run **by test Sharpe**, so reported ensemble Sharpe is selected on test.
- MU seeds 3 and 42 each have two runs: one never trades, one is 100% long. The long one was picked.

Output is a recommendation. **Hard stop:** `ensemble_config.json` is not edited without explicit go.

## Stage 2: volatility sizing (this machine, minutes)

New `src/vol_sizing.py` and `scripts/vol_sizing_test.py`. Daily weight = `min(1, target_vol / forecast_vol)`: long-only, no leverage.

- **Forecasts (3):** 20-day realized, EWMA (lambda 0.94), HAR regression refitted walk-forward. No new dependency.
- **Grid (12):** 3 forecasts x 2 targets (expanding median, 0.8x median) x 2 rebalance bands (0.05, 0.10). Next-bar fills, 10 bp fee plus spread/slippage.
- **Control:** constant weight at the **same average exposure**. Plain buy-and-hold is reported, but beating it on drawdown just by holding less does not count.
- **Data split:** choose the variant on bars before 2024-11-21 for NVDA/AMD/MU. Confirm once on the other cached tickers with enough history (AAPL, AMZN, GOOGL, INTC, META, MRVL, MSFT, RIOT, TSLA, TSM); these have not been examined in this work. NVDA/AMD/MU test bars are reported but not decisive, since AMD's have been looked at repeatedly.
- **Pass:** on the confirmation tickers, pooled Sharpe difference vs the control has a 95% date-block-bootstrap interval above 0, **or** median max drawdown is at least 25% smaller (relative) with Sharpe no worse. Otherwise drop it.
- **Env check on the winner:** replay through `TradingEnv(binary_actions=False, realistic_execution=True)` with numpy float32 weights (Python int 0/1/2 is read as a legacy action) and at least $1M balance to limit whole-share error. `PositionManager` has a fixed 5% debounce that `rebalance_band` cannot loosen.

**Hard stop:** report Stages 1-2 before any rig work.

## Stage 3: wide feature test (Threadripper)

**Setup.** Clone the branch, new venv, pinned stable CUDA torch (the dev machine runs a torch nightly; `requirements.txt` is unpinned). Run pytest, then reproduce the three-ticker result to the third decimal before scaling.

**Universe.** About 100 liquid US names across sectors, plus sector ETFs and VIX; list fixed in a config file before any results. Fetch into `data/universe/`, never over the existing caches. Picking today's large caps is survivorship-biased: buy-and-hold is inflated, so judge on cross-sectional prediction, not portfolio return.

**New features, two families:** sector-relative strength and market state (VIX, sector trend); and days since/until earnings, only if a point-in-time date source is confirmed. Otherwise earnings is dropped, not approximated.

**Extend `scripts/feature_signal_test.py`:** `--tickers`, `--workers`, date alignment (it currently requires identical dates), and a cross-sectional target (return minus sector).
- Null: shuffle in date blocks, the **same shift for all tickers**, so same-day correlation does not inflate significance. Refit models per draw.
- Parallel: process pool, `OMP_NUM_THREADS=1`, workers = physical cores - 2. Cap at 61 on Windows (pool limit).
- Holdout: final 18 months, opened once.

**Cost (estimate).** Three tickers take ~1 minute here, so 100 take ~10-30 minutes serial. With 200 refitted nulls that is roughly 30-100 CPU-hours: 4-6 days here, about **1.5-5 hours** on a 24-32 core rig. Time one draw first and extrapolate.

**Gate:** cross-sectional IC >= 0.02 with corrected q < 0.10, same sign in at least two-thirds of years, positive after costs, then confirmed on the holdout. Planted-signal control must show >= 80% power at IC 0.02, or the result is "inconclusive", not "no signal".

**Hard stop:** report before Stage 4.

## Stage 4: news on the GPUs (conditional, not approved here)

Only if Stage 3 is inconclusive or news looks like the missing input. The current source cannot backfill: `src/news_data.py:297` uses Yahoo's live feed, capped at 50 articles. GPUs only score text, so **a dated archive comes first**.

- Fix before any scoring: the Yahoo code dates news by UTC day with no market-close cutoff (look-ahead), and `merge_news_features` ignores `Ticker`.
- 3090 Ti serves the scorer; 3080 is optional. Requests need batching; today it is one call per article.
- An LLM may already know what happened to these stocks. Mask names and dates, and treat only articles after the model's training cutoff as evidence.

**PPO stays closed until Stage 3's gate passes.** If it opens, run one process per seed with `--device cpu` and separate `--run-label`, leaderboard and snapshot paths: `experiments.py` rewrites its shared history file without a lock.

## Build and delegation

- Branch `feature/vol-sizing-baselines` off the current branch, since it depends on that unmerged work.
- Approval covers **Stages 1-2 only**, built by one `general-purpose` subagent with `model: sonnet` (main session is Opus). I review the diff and run verification myself.
- Copy this plan to `.claude/plans/vol-sizing-and-rig.md`. Nothing is committed or pushed until asked.
- Protected files untouched: `ensemble_config.json`, `data/experiment_leaderboard*.csv`, `data/experiment_snapshots/`, `models/`.

## Verification

- `pytest tests/ -q`: the existing 102 pass, plus new tests: volatility weights use no future data (changing later prices leaves earlier weights unchanged), weights stay in [0, 1], and the control's average exposure matches.
- The baseline helper reproduces AMD test buy-and-hold: Sharpe 1.415, max drawdown -45.6%, return +245%.
- The vectorized winner and the env replay agree within 0.02 Sharpe at $1M.
- `git status` shows no change to protected files.

## Risks

- Volatility sizing often cuts drawdown without raising Sharpe. If it fails, the honest answer for these tickers is buy-and-hold.
- ~100 correlated US stocks carry far fewer than 100 independent bets; the planted-signal control shows whether power is real.
- Yahoo data can contain revisions and gaps; run the existing integrity checks on every new cache.
