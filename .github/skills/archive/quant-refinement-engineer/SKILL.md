---
name: quant-refinement-engineer
description: Technical framework for auditing and refactoring RL environments, designing differential trading experiments, and running cross-platform verification pipelines with Phase 1 telemetry and MaskablePPO.
user-invocable: true
---

## Overview

> **Research Status (2026-12-26):** 0 tickers are `production_ready: true` in `staging/models/ensemble_config.json` (`nvda`, `amd`, `mu`, `amzn`, `googl` are `false`; `aapl` is `"monitor"`). Single-stock Binary PPO training and daily price-signal search are **CLOSED** (`sessions/session-2026-12-10-s1-s3-conclusions.md`), equity market-timing is **PARKED** (`sessions/session-2026-12-11-fund-backtests-and-buyback-rule.md`), and active work is Track A personal portfolio policy (`src/fund_backtest.py`, `src/portfolio_policy.py`, `docs/INVESTMENT_POLICY.md`). `EnsembleAgent` (`src/trading_agent.py`) enforces `production_ready` and raises `RuntimeError` for `false`/unset unless `allow_unvalidated=True` is passed for offline diagnostics. Preserved as reusable reference if RL work resumes.

The `quant-refinement-engineer` skill translates diagnostic algorithmic audits (such as policy collapse, value overestimation, and reward hacking) into precise codebase mutations, rigorous experimental designs, and executable CLI pipelines. 

This skill ensures that environment modifications (e.g., removing action loops, enforcing economic drag, and verifying action masking) are executed systematically across platforms (Windows/macOS), keeping candidate models aligned with strict validation baselines before any promotion.

---

## Dependencies

To execute this skill, the agent must have access to:
* **Core Environment Code:** Python source files managing the simulation layer (`src/trading_env.py`, `src/exit_manager.py`, `src/market_impact.py`, `src/experiments.py`).
* **Configuration Layer:** Canonical ensemble configuration (`staging/models/ensemble_config.json`) and experiment CLI flags (`src/experiments.py`).
* **Telemetry & Evaluation:** Phase 1 telemetry (`--phase1-telemetry` writing to `data/audit/phase1_runs/{run_label}/seed{seed}/`) and `scripts/evaluate_sweep.py`.
* **Extended Libraries:** Deep reinforcement learning frameworks supporting discrete action masking (`stable-baselines3`, `sb3-contrib`).

---

## Technical Workflow

The agent must execute engineering and experimentation tasks across four distinct operational phases:

### 1. Environment Codebase Mutation & Audit Protocols
The agent audits or refactors `src/trading_env.py` and CLI wiring in `src/experiments.py` to eliminate environment loopholes.
* **Economic Drag Enforcement:** Confirm transaction penalties, spread costs, slippage, and optional Almgren-Chriss impact (`src/market_impact.py`) are deducted in execution and reward paths (`--reward-ignore-transaction-cost` and `--train-zero-friction` are opt-in diagnostic flags, default `False`).
* **Action Bonus Excision:** Eliminate structural reward-hacking loops by setting `--reward-action-bonus-scale 0.0` when auditing churn and verifying `--max-weight-delta-per-step` is non-zero.
* **Cooldown Observation (`use_cooldown_obs`):** **Already implemented** in `src/trading_env.py` and exposed via `--use-cooldown-obs` in `src/experiments.py`. Verify the normalized cooldown flag ($0.0$ or $1.0$) matches the checkpoint's observation layout during both training and evaluation.

### 2. Action Masking (`MaskablePPO`)

`action_masks()` and `sb3_contrib.MaskablePPO` routing are **already implemented** in `src/trading_env.py` and `src/experiments.py` (`--use-action-masking`). When auditing or modifying them:
* **Mask Generation Function:** Verify `TradingEnv.action_masks()` aligns with `min_hold_bars` and cooldown state across both training and evaluation wrappers.
* **Algorithm Adaptation:** Verify `--use-action-masking` selects `sb3_contrib.MaskablePPO` consistently in training and `src/ensemble.py` loading.

### 3. Differential Experiment Design

Every programmatic fix must be treated as an isolated treatment variant ($V_1$) to be statistically tested against the current broken baseline baseline configuration ($V_0$).

* **Control ($V_0$):** The legacy production model running under legacy settings (e.g., `reward_ignore_transaction_cost = True`).
* **Treatment ($V_1$):** The mutated architecture containing the targeted fix.
* **Validation Parameters:** Run identical seeds, lookback intervals, and market regimes across variants. Evaluate tracking metrics: Policy Entropy stability, Value Network MSE, Turnover Rate reduction, and Max Drawdown containment.

### 4. Cross-Platform Execution Framework

The agent must provide bulletproof, platform-agnostic terminal execution blocks to invoke the engineering pipelines cleanly on both Windows (PowerShell/CMD) and macOS/Linux (Zsh/Bash).

---

## Mandatory Output Format

The agent must output its operational blueprint in the exact structure defined below.

### 1. Experiment Design Specification

A clear outline defining the experimental boundaries.

* **Target Tickers:** Specify model variants to run (e.g., `MU-Retrain-EntropyFix`, `AMD-MaskedPPO`).
* **Hyperparameter Matrix Changes:** Clear key-value diff blocks detailing configuration updates.
* **Hypothesis Criteria:** Mathematical statements of success (e.g., $\text{Value MSE}_{V_1} < \text{Value MSE}_{V_0}$ by at least 30%; Policy Entropy $H(\pi) > 0.40$).

### 2. Automated Refactoring Code Diff

Provide clean, copy-pasteable Unified Git Diffs or direct file mutation templates showing exactly where code needs to change in `src/trading_env.py` or configuration files.

### 3. Cross-Platform Execution Block

Provide explicit terminal code blocks structured cleanly for easy copy-pasting.

#### 🌐 macOS / Linux (Zsh & Bash Terminal-Centric Workflow)

```bash
# 1. Activate virtual environment
source .venv/bin/activate

# 2. Execute controlled experiment sweep via src/experiments.py with Phase 1 telemetry
.venv/bin/python3 src/experiments.py --ticker amd --seeds 3,7,13,21,42 \
  --execution-mode next_bar --binary-actions --use-action-masking --use-cooldown-obs \
  --use-stationary-features --min-hold-bars 1 --max-weight-delta-per-step 0.10 \
  --realistic-execution --phase1-telemetry --n-envs 4 \
  --run-label amd-masked-ppo-diag --append

# 3. Evaluate against the 6 promotion gates (inspect telemetry in data/audit/phase1_runs/)
.venv/bin/python3 scripts/evaluate_sweep.py --leaderboard data/experiment_leaderboard.csv \
  --ticker AMD --label amd-masked-ppo-diag
```

#### 🪟 Windows (PowerShell Execution Policy & Commands)

```powershell
# 1. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Execute controlled experiment sweep via src/experiments.py with Phase 1 telemetry
.\.venv\Scripts\python.exe src/experiments.py --ticker amd --seeds 3,7,13,21,42 `
  --execution-mode next_bar --binary-actions --use-action-masking --use-cooldown-obs `
  --use-stationary-features --min-hold-bars 1 --max-weight-delta-per-step 0.10 `
  --realistic-execution --phase1-telemetry --n-envs 4 `
  --run-label amd-masked-ppo-diag --append

# 3. Evaluate against the 6 promotion gates (inspect telemetry in data/audit/phase1_runs/)
.\.venv\Scripts\python.exe scripts/evaluate_sweep.py --leaderboard data/experiment_leaderboard.csv `
  --ticker AMD --label amd-masked-ppo-diag
```

### 4. Success Metrics & Promotion Acceptance Criteria

A rigorous quantitative scorecard defining what qualifies a model for promotion back to the main offline framework.

* **Entropy Bounds:** Realized out-of-sample entropy tracking limits.
* **Slippage & Drag Realism Test:** Minimum validation score when transaction costs are completely uninsulated.
* **The 6-Gate Re-Evaluation Hook:** Clear passing directives mapping the variant back into the offline gates framework for ultimate deployment verification.

---

## Common Mistakes to Avoid

> ❌ **Asymmetric Environment Signatures:** Modifying reward logic or adding action masks in the training code without updating the evaluation wrappers, leading to broken data streams and immediate state-contract mismatches in production.
> ❌ **Relative Path Breakage across OS Environments:** Using hardcoded Unix forward-slashes (`/`) or Windows back-slashes (`\`) inside Python path scripts. Always enforce platform-agnostic file pathing using `os.path` or `pathlib.Path`.
> ❌ **Failing to Verify Virtual Environment Scope:** Running execution pipelines globally instead of forcing the exact environment layer target, masking missing dependencies (like missing `sb3-contrib` modules) until runtime execution fails.
> ❌ **Over-tuning Entropy Weights ($\beta$):** Cranking up the entropy penalty so high to fix an always-long model (like MU) that the agent drops down into complete white-noise random behavior, breaking structural alpha entirely.
