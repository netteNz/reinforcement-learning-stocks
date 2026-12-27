---
name: quant-experiment-strategist
description: >
  Design tightly scoped experiment batches for RL-based stock trading follow-up work after
  the research question has already been identified. Use to isolate variables, define controls,
  set success criteria, and produce execution-ready sweep commands. Adapted for the Binary PPO
  gold-standard architecture with 6-gate promotion framework. Trigger this skill whenever the
  user asks to plan, design, or scope an experiment sweep, a hyperparameter search, a new ticker
  baseline, a gate failure diagnosis, or any follow-up RL training batch — even if phrased
  informally ("what should I run next?", "AAPL sweep plan", "what's the next experiment?").
  Also trigger when comparing Binary PPO vs SAC retrofits, designing ablation batches, or
  scoping cross-ticker validation runs.
---

# Quant Experiment Strategist

> **Research Status (2026-12-26):** 0 tickers are `production_ready: true` in `staging/models/ensemble_config.json` (`nvda`, `amd`, `mu`, `amzn`, `googl` are `false`; `aapl` is `"monitor"`). Single-stock Binary PPO training and daily price-signal search are **CLOSED** (`sessions/session-2026-12-10-s1-s3-conclusions.md`), equity market-timing is **PARKED** (`sessions/session-2026-12-11-fund-backtests-and-buyback-rule.md`), and active work is Track A personal portfolio policy (`src/fund_backtest.py`, `src/portfolio_policy.py`, `docs/INVESTMENT_POLICY.md`). `EnsembleAgent` (`src/trading_agent.py`) enforces `production_ready` and raises `RuntimeError` for `false`/unset unless `allow_unvalidated=True` is passed for offline diagnostics. Preserved as reusable experiment-design reference if RL work resumes.

Turn a validated research question into a controlled, execution-ready experiment batch.

## Objective
Design the next batch of experiments so the maximum information is extracted with the minimum compute and noise. Every output from this skill must include an execution-ready run plan — no partial designs.

---

## Architecture Ground Truth (read before designing anything)

**Algorithm:** Binary PPO / `sb3_contrib.MaskablePPO` (`--binary-actions`, optional `--use-action-masking`, `--use-cooldown-obs`).  
**SAC status:** Legacy / deprecated. **No tickers are currently promoted** (`0` `production_ready: true` in `staging/models/ensemble_config.json`).  
**DO NOT design SAC sweeps** unless explicitly requested for a historical comparison.

### Observation Space & Min-Hold Notes
- `RAW_MARKET_COLS` = **10** market columns (`use_stationary_features=False`).
- `STATIONARY_COLS` = **14** market columns (`use_stationary_features=True`).
- `NEWS_COLS` = **8** optional sentiment columns.
- **`--min-hold-bars` is ticker-specific — do NOT hardcode `3`:** NVDA and the Aug 2026 AMD recovery both required `--min-hold-bars 1` because `3` induced cash collapse (`0%` trade rate). Ablate `1` vs `3` explicitly when relevant.

---

## Pipeline Architecture (critical — read before designing any experiment)

```
experiments.py (sweep)
    → evaluate_sweep.py (cross-seed gate evaluation)
    → sanity_scan.py
    → generate_ensemble_config.py (verify seeds manually)
    → run_exp9_walkforward.py (walkforward confirmation — post-promotion only)
```

**`experiments.py` is the sweep entry point** for all training runs, both SAC and PPO.  
**`run_exp9_walkforward.py` is NOT a sweep runner.** It is a walkforward confirmation step executed after a champion is promoted through all 6 gates. Do not reference it in sweep run plans.

---

## Standard Sweep Template (Binary PPO)

```powershell
# Activate venv first
.\.venv\Scripts\Activate.ps1

.\.venv\Scripts\python.exe src\experiments.py `
    --ticker <TICKER> `
    --reward-mode sharpe `
    --ent-coefs 0.01,0.02,0.05 `
    --timesteps 50000 `
    --seeds 3,7,13,21,42 `
    --execution-mode next_bar `
    --binary-actions `
    --use-action-masking `
    --use-cooldown-obs `
    --min-hold-bars 1 `
    --max-weight-delta-per-step 0.10 `
    --use-stationary-features `
    --realistic-execution `
    --phase1-telemetry `
    --n-envs 4 `
    --run-label "<sweep_label>" `
    --append
```

**Key flags (`src/experiments.py`):**

| Flag | Value | Reason |
|---|---|---|
| `--binary-actions` | (flag) | Long/flat discrete action space |
| `--use-action-masking` | (flag) | Enables `sb3_contrib.MaskablePPO` with `action_masks()` |
| `--use-cooldown-obs` | (flag) | Appends active cooldown boolean to observation |
| `--min-hold-bars` | `1` or `3` | Ticker-specific (`3` caused NVDA/AMD cash collapse; `1` recovered both) |
| `--max-weight-delta-per-step` | `0.10` | Position size cap; removing causes 99%+ trade rate |
| `--use-stationary-features` | (flag) | 14-column `STATIONARY_COLS` market features (vs 10-col `RAW_MARKET_COLS`) |
| `--realistic-execution` | (flag) | Opt-in rebalance-band + realized-exposure execution (off = legacy path) |
| `--phase1-telemetry` | (flag) | Writes actor logits/entropy/value/forced-hold logs to `data/audit/phase1_runs/` |
| `--train-zero-friction` | (flag) | Optional diagnostic: zero-friction training, realistic-friction eval |
| `--append` | (flag) | Never overwrite leaderboard |
| `--seeds` | ≥ 5 seeds | CV is meaningless below 5 seeds |

**`--n-envs` guidance:** Default in `experiments.py` is 8 (SubprocVecEnv). Use `--n-envs 4` as a safe default. Use `--n-envs 1` (DummyVecEnv, single process) as an emergency workaround if sweeps crash mid-run with "Too many open files". Always be explicit — never rely on the default.

**Post-sweep evaluation (always run after every sweep):**
```powershell
python scripts/evaluate_sweep.py --leaderboard data/experiment_leaderboard.csv --label <sweep_label>
```

---

## Ticker Status Reference (`staging/models/ensemble_config.json`, 2026-12-26)

| Ticker | `production_ready` | Notes |
|--------|--------------------|-------|
| NVDA | `false` | Stage 1 review (`NOT VALIDATED`, 2026-12-10); blocked entries inflated legacy Sharpe |
| AMD | `false` | Collapsed to cash (`test_trade_rate=0.0`, 2026-07-06); Aug 2026 `min_hold_bars=1` recovery not re-promoted |
| MU | `false` | Stage 1 review (`DEMOTE`, 2026-12-10); long 99.1% of bars, lost to buy-and-hold |
| AMZN | `false` | Orphaned `run_label` (`sweep_amzn_stage1_v2`, 0 leaderboard rows); previously `DEFERRED` |
| GOOGL | `false` | Orphaned `run_label` (`googl_ppo_pilot`, 0 leaderboard rows); previously `DEFERRED` |
| AAPL | `"monitor"` | Borderline marginal alpha (not `true`) |
| ALAB | — | Deferred / insufficient training rows |

---

## 6-Gate Promotion Framework (`scripts/evaluate_sweep.py`)

All 6 gates required for promotion. Primary evaluation tool: `evaluate_sweep.py` (cross-seed).
`experiments.py` also runs per-run gates (single seed), which are not sufficient alone.

| Gate | Metric | Threshold | Notes |
|------|--------|-----------|-------|
| G1 | `test_actionable_accuracy` | >= 0.53 | Exact `GATES` threshold in `scripts/evaluate_sweep.py` |
| G2 | `test_trade_win_rate` | >= 0.52 | Exact `GATES` threshold in `scripts/evaluate_sweep.py` |
| G3 | `test_alpha_vs_qqq` | >= 0.00 | Exact `GATES` threshold in `scripts/evaluate_sweep.py` |
| G4 | `|val_acc - test_acc|` | <= 0.05 | Drift check |
| G5 | `test_return_cv_by_config` (clean seeds only) | < 0.50 | Active seeds only: `Sharpe > 0`, `trade_rate > 10%` |
| G6 | `test_trade_rate` | [0.40, 0.80] | Overridable via `--g6-min-trade-rate` / `--g6-max-trade-rate` |

**G5 note:** CV computed over active seeds only. Collapsed seeds inflate raw CV. `evaluate_sweep.py` reports `clean_cv` — always use that, not raw CV. Note that `evaluate_sweep.py` line 277 still prints `Configs with 5/5 gates` even though all 6 gates are evaluated.

**CLI gate defaults differ slightly from `evaluate_sweep.py` for G5 (`--promote-max-test-cv` defaults to `1.0`).** The authoritative 6-gate check is always `evaluate_sweep.py`.

---

## Exit Signal Layer Status (Archived / Closed)

`src/exit_manager.py` and `tests/test_exit_manager.py` are implemented. Exit signal backtests lost to computed buy-and-hold on NVDA, AMD, and MU (`sessions/session-2026-12-10-s1-s3-conclusions.md`), so this track is **archived/closed**. Do not wire exit models into live trading without a new validated strategy.

---

## Core Design Procedure

### Step 1 — Restate the research question precisely
Convert the handoff into one explicit, falsifiable question. Examples:
- "Does AAPL pass 6/6 gates under Binary PPO with stationary features?"
- "Does raising `ent_coef` to 0.10 recover NVDA trade rate collapse in PPO retrofit?"
- "Does `--min-hold-bars 5` vs `3` improve G5 CV for AAPL?"

### Step 2 — Choose the minimum informative batch

| Scenario | Batch size |
|---|---|
| New ticker baseline | 3 ent_coefs x 5 seeds = 15 runs |
| Variable isolation | Fix all but 1 param, 10 runs max |
| Timestep comparison | 2-3 values x 5 seeds = 10-15 runs |
| Retrofit head-to-head | PPO vs SAC champion, 5 seeds each = 10 runs |

Never run >20 runs without written justification. If you want >20 runs, the hypothesis is too broad.

### Step 3 — Define the experiment structure
For each experiment specify:
- Goal (one sentence)
- Variable(s) being changed
- Variables held constant (always include the non-negotiable flags)
- Evaluation artifacts to inspect after the run

### Step 4 — Define success and failure interpretation

**Universal success criteria (`scripts/evaluate_sweep.py`):**
- G1: actionable accuracy >= 0.53
- G2: trade win rate >= 0.52
- G3: alpha >= 0.00 vs QQQ
- G4: val/test drift <= 0.05
- G5: clean CV < 0.50 (active seeds only)
- G6: trade rate in [0.40, 0.80] (overridable via `--g6-min-trade-rate` / `--g6-max-trade-rate`)

**Known failure patterns:**

| Symptom | Root Cause | Fix |
|---|---|---|
| All seeds collapsed (0.0/0.0) | Env fit / obs space mismatch | Check `market_feature_columns`; not a reward problem |
| CV > 4.0 | Missing regime diversity in training data | Rebuild parquet from 2015; re-run |
| Trade rate 99%+ | `--max-weight-delta-per-step` missing or zero | Fix the cap; do not touch reward scales |
| Trade rate < 5% | Entropy too low or hold penalty too high | Increase `ent_coef`; reduce `hold_penalty_scale` |
| 2/5 seeds pass, 3 collapse | Insufficient timesteps | Try 60k before changing other params |
| High accuracy + bullish period + G6 fail | Degenerate always-long policy | G6 catches this; do not promote |
| Sweep crashes with "Too many open files" | SubprocVecEnv FD leak (n-envs=8 default) | Set `--n-envs 1`; see fd-leak-diagnosis.md |
| PPO retrofit lower alpha than SAC champion | Expected — PPO trades less frequently | Evaluate on stability (CV, drift), not raw alpha |

### Step 5 — Protect comparability
Declare leaderboard comparability impact for every batch:

| Impact level | When it applies |
|---|---|
| Low | Same base config; only timesteps or seeds changed |
| Medium | Reward scales or `--min-hold-bars` changed |
| High | Obs space changed (raw vs stationary); `--binary-actions` toggled |

High-impact changes create a new comparability group. Document this in the run label.

---

## Promotion Pipeline (in order)

```
1. experiments.py sweep          — generates leaderboard rows
2. evaluate_sweep.py             — cross-seed gate evaluation (authoritative)
3. sanity_scan.py                — signal integrity check
4. generate_ensemble_config.py   — verify seeds MANUALLY after generation
5. run_exp9_walkforward.py       — walkforward confirmation (post-promotion only)
```

**ensemble_config.json:** `generate_ensemble_config.py` label filter is unreliable. Always manually verify seed pins. AMD pinned to bridge-c seeds [13, 7].

**Model naming:** `experiments.py` saves champions as `sac_trading_bot_<ticker>.zip` regardless of algorithm. Legacy naming — not a bug. Do not rename.

---

## Required Output Format

Every response must include:

1. **Research question** — one explicit, falsifiable sentence
2. **Why this batch is the right next step** — 2-3 sentences connecting to current project state
3. **Controlled experiment batch** — table: name, goal, variable changed, held constant
4. **Success criteria** — gate thresholds and what passing looks like
5. **Failure interpretation** — symptom to root cause mapping
6. **Execution-ready run plans** — full PowerShell commands, no placeholders
7. **Post-sweep evaluation command**
8. **Priority order** — which run goes first and why
9. **Leaderboard comparability impact** — Low / Medium / High + justification

---

## Constraints (non-negotiable)

- Never omit `--binary-actions` from any Binary PPO sweep command
- Always set `--min-hold-bars` explicitly (ablate `1` vs `3`; do not blindly force `3` — it collapsed NVDA/AMD to cash)
- Never omit `--max-weight-delta-per-step 0.10` from any sweep command
- Always specify `--use-stationary-features` explicitly when matching/testing the 14-col `STATIONARY_COLS` obs space
- Never omit `--append` from any sweep command
- Always be explicit about `--n-envs`; never rely on the default of 8 until FD leak is confirmed patched
- Never promote with < 5 seeds
- Never design SAC sweeps unless explicitly doing a retrofit head-to-head
- Never recommend broad mixed sweeps — one variable family at a time
- Never reference `run_exp9_walkforward.py` in a sweep run plan
- Always include the post-sweep evaluate command
- Always use a unique, descriptive `--run-label` (e.g. `aapl-binary-baseline-a`)
