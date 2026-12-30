# Claude Instructions for RL Stocks Trading Bot

**Project:** Reinforcement Learning Trading Bot / Isolated Quant Research Harness  
**Last Updated:** 2026-12-30  
**Python Environment:** `.venv/` (use `.venv/Scripts/python` on Windows, `.venv/bin/python3` on macOS/Linux)

---

## Quick Project Summary

A **multi-seed RL ensemble trading system** (legacy track, closed) alongside an active **isolated cross-sectional quant research harness (`src/research/`)** with purged walk-forward CV, multi-trial DSR, dual-GPU sharding, and TradeView v2 export.

**Current Status (2026-12-30):**
- **0 tickers are `production_ready: true`** in `staging/models/ensemble_config.json` (NVDA, AMD, MU, AMZN, GOOGL are `false`; AAPL is `"monitor"`).
- **Single-stock PPO training and daily price-signal search are CLOSED** after Stages 1–3 (`sessions/session-2026-12-10-s1-s3-conclusions.md`).
- **Equity market-timing (200-day SMA trend rule, `halfway` buy-back rule, recovery rules) is PARKED** (`sessions/session-2026-12-11-fund-backtests-and-buyback-rule.md`).
- **Track 1 (`crypto_carry_v2` PR #4, `crypto_carry_v3` PR #7, look-ahead fix PR #11 `2828ccc`):** `v2` passed the single-shot 394-day holdout (`carry_taker_t3_vt15`: `+1.595` net Sharpe, `-12.2%` max DD); `v3` added causal 30d `BTC`-beta hedging (`b30_hedged_t3_vt15`, holdout locked). After PR #11 removed look-ahead `fwd_return` coin selection and fixed unscored tranche P&L/beta accounting, and PR #12 purged labels that crossed into the holdout, dev best-known results are: `v3` **`+1.698` Net SR** (`3/3` gates in every stress case; `DSR(27) = 0.953` across all 27 v1–v3 trials); `v2` **`+1.543` Net SR** (`3/3` best-known, **fragile**: at `+1.463` under `+50%` terminal stress it **fails the `1.5` Sharpe gate, `2/3`**).
- **Track 2 (`edgar_diff_v1` PR #6):** 25-stock pilot merged (`lexical_only`: `Mean IC +0.0405`, `Net SR -0.019`, `1/3` gates; FinBERT/LLM degraded Sharpe); holdout locked. **CLOSED** after `edgar_diff_v2` (150 small/mid caps, 9 EDGAR trials in total: primary `fulltext_yoy` `Mean IC +0.0036` (`t +0.38`), `Net SR -0.029`, `DSR(9) 0.056`; the pilot's IC did not replicate).
- **US-venue check (`hyperliquid_carry_v1` PR #8 `d6c34c7`, merged):** Pre-registered HL-native signal **FAIL** (`-0.488` Net SR). Post-hoc Cross-Venue Oracle (`data.binance.vision` → Hyperliquid) corrected from un-gated `+2.144` to **`+1.285` Net SR @ `10 bp` RT** (`+1.030` @ `19 bp` RT, `-14.4%` Max DD, `885` dev days) once Hyperliquid's `$1M` 30d ADV / 30-bar eligibility applies — below the `1.5` gate; forward paper-tracking only (`production_ready: false`). **Delay caveat:** these figures trade at the UTC close, but Binance Vision published each of the last 5 days' files 8-11h later. Trading 1 day late gives `+0.949` @ `10 bp` / `+0.699` @ `19 bp` (`-24.3%` Max DD @ `10 bp`). **Access:** Hyperliquid's terms (June 15, 2026) bar US residents from its site, so treat this as research only.
- **Live oracle (PR #9 `09eee03`, merged):** v2 weight export contract + `scripts/live_carry_snapshot.py`: Hyperliquid 30d `$1M`/30-bar rule, strict JSON `null`s, `rule_version` paper log, honest cross-venue `research_metrics`. **Fails closed:** a failed Binance or Hyperliquid download, a partly published day, or a missing `BTC` hedge stops the run before anything is written. `trading-dashboard` PR #3 (`1f940fb`) is live on the Pi, synced on `2026-12-30` to the `2026-12-29` `hl_elig_30d_1m_v2` Carry Book (`26` coins, `net_sharpe: 1.2849`), with `CARRY_SYNC_TARGET` configured in `.env`.
- **Now: forward paper test.** `python scripts/run_daily_carry.py` logs the book, scores it at the Hyperliquid prices available when it was logged, and syncs it to the Pi when `CARRY_SYNC_TARGET` is set. `t_0` (`2026-12-29T00:00:00Z`, `prices_at_utc: 2026-12-30T19:46:30Z`, `13` legs, `0` missing marks) is logged. Run it by hand each day after about 12:30 UTC. Rules are frozen in `experiments/hyperliquid_carry_v1/FORWARD_TEST.md`. Paper only.
- **Zero-lag OKX oracle (`okx_carry_oracle_v1`): CLOSED, negative (`1/3` gates).** `okx carry` (`0d`, `bar=1Dutc`, `36` matched HL-eligible coins, `885` dev days) beat `1d`-delayed Binance Vision `carry_taker` (`+1.385` vs `+0.859` @ `10bp`; `+1.126` vs `+0.604` @ `19bp`, `-18.3%` DD PASS) but failed Gate 1 (`NW-t +0.95 < 1.50`, `DSR(38) 0.4659`) and Gate 3 (`2023` `-0.579`). Offshore real-time REST oracle search is closed; `hl_elig_30d_1m_v2` stays frozen. See `experiments/okx_carry_oracle_v1/REPORT.md`.
- **Phase 4 is finished, all negative.** **4A** (`crypto_carry_4h_v1`, 4h features + GPU ranker, 603 coins): `xgb_rank` `Net SR +0.117`, `Max DD -32.2%`, `DSR(36) 0.028`, 4 of 6 gates failed; fixed-formula control `+1.253` on the same coins and prices. **Learned ranking for crypto carry is CLOSED**: no retuning, extra seeds or features. **4B** (`edgar_diff_v2`) closed the EDGAR track; **4C** is skipped. See `experiments/crypto_carry_4h_v1/REPORT.md` and `experiments/edgar_diff_v2/REPORT.md`.
- **401(k) sell/buy rules (`trend_401k_v1`): CLOSED, negative.** Paired sell and buy rules on the stock part of a 70/30 mix (fixed 200-day, and a yearly learned pair) failed against holding and an equal-risk plain mix in the US and abroad. The plain mix stays. No new rule values, objectives or periods on this data. See `experiments/trend_401k_v1/REPORT.md`.
- **`EnsembleAgent` (`src/trading_agent.py`) enforces `production_ready`:** raises `RuntimeError` for `production_ready: false` (or unset/`null`) unless `allow_unvalidated=True` is explicitly passed for offline diagnostics.

---

## Development Setup

### Virtual Environment

```bash
# Windows PowerShell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# macOS/Linux
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Configuration

Create `.env` in repo root for API keys:
```env
GEMINI_API_KEY=your_key_here
NEWS_SENTIMENT_PROVIDER=hybrid
OLLAMA_URL=http://127.0.0.1:11434/api/generate
```

### Running the Dashboard

```bash
# Main Signal Analytics dashboard
streamlit run src/dashboard/main.py

# With custom port
streamlit run src/dashboard/main.py --server.port 8502
```

---

## Core Architecture

### Directory Structure

```
src/
├── trading_env.py           # Gymnasium environment + PositionManager
├── experiments.py           # Main experiment runner (walk-forward, SAC/PPO)
├── ensemble.py              # Multi-seed ensemble inference (loads SparseEnsemble)
├── exit_manager.py          # Exit rules & position management
├── signal_analytics.py      # Signal metrics (Sharpe, accuracy, win rate)
├── market_data.py           # Yahoo Finance data + feature engineering
├── feature_engineering.py   # Technical indicators (RSI, MACD, ATR, etc.)
└── dashboard/               # Streamlit UI components
    ├── main.py              # Router + sidebar controls
    ├── config.py            # Paths, defaults, gates
    ├── model_utils.py       # Model discovery/loading
    ├── data_utils.py        # Market data loading, signal eval
    ├── pages/               # Page components
    │   ├── signal_analytics.py
    │   ├── experiments.py
    │   ├── experiment_insights.py
    │   └── performance_analytics.py
    └── components/          # Reusable UI widgets

staging/models/
├── ensemble_config.json     # *** CANONICAL ensemble seed config ***
├── nvda/                    # Ticker subdirs
├── amd/
└── mu/

data/
├── tech_training_data.csv                # Market data + features
├── experiment_leaderboard.csv            # Main results leaderboard
├── experiment_summary.json               # Experiment metadata
├── dashboard_signals/                    # Exported signals for web dashboard
│   ├── nvda_signals.json
│   ├── amd_signals.json
│   └── mu_signals.json
└── audit/                                # Exit backtest reports

tests/
├── test_ensemble.py                      # Ensemble loading/inference
├── test_exit_manager.py                  # Exit logic verification
├── test_signal_alignment.py              # No look-ahead verification
└── ...

scripts/
├── backtest_exit_rules.py                # ExitManager ablation runner
├── evaluate_sweep.py                     # Post-experiment evaluation + gates
├── export_signals_for_dashboard.py       # Signal export script
└── analyze_reward_divergence.py          # Diagnostic analysis
```

### Key Files & Entry Points

| File | Purpose |
|------|---------|
| `src/dashboard/main.py` | Dashboard entry point (page router, sidebar) |
| `src/experiments.py` | Training orchestrator (walk-forward, SAC/PPO, gates) |
| `src/ensemble.py` | Multi-seed voting/averaging inference |
| `staging/models/ensemble_config.json` | **Single source of truth** for production ensembles |
| `src/exit_manager.py` | Exit rule logic (trailing stop, profit take, etc.) |
| `src/signal_analytics.py` | Signal quality metrics computation |
| `src/trading_env.py` | Gymnasium env + PositionManager (P&L tracking) |
| `data/experiment_leaderboard.csv` | All model results + metrics |

---

## Critical Concepts

### Ticker Promotion Status (2026-12-26 — supersedes earlier tables)

| Ticker | `production_ready` | Basis |
|--------|--------------------|-------|
| **NVDA** | `false` | Stage 1 review (`NOT VALIDATED`, 2026-12-10): old-path Sharpe inflated by blocked entries; always-long scores 1.461 vs 0.744 buy-and-hold. |
| **AMD** | `false` | Un-promoted 2026-07-06: policy collapsed to cash (`test_trade_rate = 0.0`). |
| **MU** | `false` | Stage 1 review (`DEMOTE`, 2026-12-10): long 99.1% of bars, Sharpe 1.988 vs 2.073 buy-and-hold. |
| **AMZN** | `false` | Un-promoted 2026-12-26: orphaned `run_label` (`sweep_amzn_stage1_v2`, 0 leaderboard rows); previously `DEFERRED`. |
| **GOOGL** | `false` | Un-promoted 2026-12-26: orphaned `run_label` (`googl_ppo_pilot`, 0 leaderboard rows); previously `DEFERRED`. |
| **AAPL** | `"monitor"` | Borderline marginal alpha (not `true`). |

Single-stock Binary PPO training and daily price-signal search are **closed**; see `sessions/session-2026-12-10-s1-s3-conclusions.md` and `data/audit/promotion_review/summary.md`. Historical note: min-hold and feature-space settings remain per-ticker in `staging/models/ensemble_config.json`.

### Ensemble Configuration (staging/models/ensemble_config.json)

**Structure:**
```json
{
  "nvda": {
    "active_seeds": [3, 13, 7, 42],
    "ensemble_method": "voting",
    "run_label": "nvda-ppo-minhold1-extended",
    "leaderboard_csv": "data/experiment_leaderboard.csv",
    "min_hold_bars": 1,
    "use_stationary_features": false,
    "use_cooldown_obs": false,
    "production_ready": true
  },
  "amd": { ... },
  "mu": { ... }
}
```

This is **manually maintained** and the canonical source for production models.

### 6-Gate Promotion Framework

| Gate | Metric | Threshold | Notes |
|------|--------|-----------|-------|
| 1 | Test actionable accuracy | ≥ 0.525 | Lowered for Binary PPO |
| 2 | Test trade win rate | ≥ 0.50 | Lowered for Binary PPO |
| 3 | Test alpha vs QQQ | ≥ 0.0005 | Tightened for alpha-first |
| 4 | \|Val accuracy - Test accuracy\| | ≤ 0.05 | Generalization gap |
| 5 | Test return CV by config | < 0.50 | Tightened for PPO stability |
| 6 | Test trade rate | ∈ [0.40, 0.80] | Gate 6 waiver possible for high-momentum sectors |

**Gate 6 Waiver** can be granted if Gates 1–5 pass + trade_win_rate ≥ 0.54 + penalty tuning unresponsive + ticker in documented bull cycle (e.g., semiconductor upcycle for MU).

---

## Common Workflows

### 1. Run an Experiment Sweep

```bash
# Full sweep (walk-forward validation)
python src/experiments.py --ticker nvda --seeds 3,13,7,42 --binary-actions --timesteps 80000 \
  --reward-hold-penalty-scale 0.01 --min-hold-bars 1 --run-label nvda-exp10

# Fast smoke test (2 seeds, 2k timesteps)
python src/experiments.py --ticker nvda --seeds 3,13 --binary-actions --timesteps 2000 --max-runs 2

# With stationary features (AMD/MU)
python src/experiments.py --ticker amd --seeds 13,21,7,42 --binary-actions --use-stationary-features \
  --min-hold-bars 3 --timesteps 60000 --run-label amd-masked-ppo-v1
```

### 2. Evaluate & Promote a Sweep

```bash
# Evaluate a completed sweep against 6 gates
python scripts/evaluate_sweep.py --leaderboard data/experiment_leaderboard.csv \
  --ticker AMD --label amd-masked-ppo-v1 --promote

# Promote manually (update ensemble_config.json)
# Edit: staging/models/ensemble_config.json → add/update "amd" entry with new seeds
```

### 3. Tune Signals via Dashboard

```bash
# Open dashboard
streamlit run src/dashboard/main.py

# Workflow:
# 1. Select "Signal Analytics" page
# 2. Pick ticker (NVDA, AMD, MU, etc.)
# 3. Enable "Use Ensemble" toggle
# 4. Adjust threshold, horizon, min_hold_bars
# 5. Click "Run Analytics" → view Sharpe, win rate, confusion matrix
# 6. Inspect individual seed performance
```

### 4. Test Exit Rules (ExitManager)

```bash
# Full val sweep + test evaluation
python scripts/backtest_exit_rules.py --ticker nvda

# Test-only for a specific config
python scripts/backtest_exit_rules.py --ticker nvda --config profit_take_2pct --test-only

# Weighted voting ensemble
python scripts/backtest_exit_rules.py --ticker amd --voting-method weighted
```

Output: `data/audit/exit_backtest/backtest_summary.md`

### 5. Run Tests

```bash
# All tests
pytest tests/ -v

# Specific test
pytest tests/test_ensemble.py -v

# Test without captured output
pytest tests/test_ensemble.py -v -s
```

---

## Data Pipeline

### Market Data Loading

```python
from src.market_data import get_tech_training_data

# Load daily OHLCV + features
df = get_tech_training_data(
    include_news=True,           # Add sentiment features
    use_stationary_features=True # Log returns, normalized indicators
)

# Structure:
# Columns: Date, Open, High, Low, Close, Volume, RSI, MACD, ATR, ...
# Also: train/val/test split labels in 'split' column
```

### Feature Engineering

- **Raw features:** Open, High, Low, Close, Volume
- **Technical indicators:** RSI, MACD, Bollinger Bands, ATR, SMA 20/50
- **Stationary features:** Log returns, normalized indicators (for AMD/MU)
- **News sentiment:** Optional daily sentiment aggregation (TBD)

---

## Testing & Verification

### Run Smoke Tests

```bash
# Quick integration test
python tests/test_script.py

# Full test suite
pytest tests/ -v
```

### Critical Test Areas

1. **No look-ahead leakage** — test data never sees future prices
2. **Ensemble loading** — seeds load correctly from leaderboard
3. **Exit manager logic** — exit rules fire correctly
4. **Reward calculation** — no future data in reward shaping
5. **Weight delta capping** — position sizing respects constraints

---

## Exit Signal Phase 3 (Archived / Closed)

Exit signal backtests lost to computed buy-and-hold on NVDA, AMD, and MU (see `sessions/session-2026-12-10-s1-s3-conclusions.md`), and `scripts/backtest_exit_rules.py` has known feature-layout mismatches for NVDA/MU. This track is **archived**; do not wire these models into live trading without a new validated strategy. See `PROJECT_STATE.md` top addendum for current status.

---

## Azure Scope (Foundry Agent Work)

For anything Azure-related in this project (see `FOUNDRY_AGENT_SPEC.md` for the current Foundry agent design), keep scope narrow:

- **In scope:** Microsoft Foundry (Agent Service, model deployments), Azure OpenAI / Foundry Models, Azure AI Search (if RAG is added later). These are the must-haves for the agent's live-API design.
- **Out of scope by default:** broader Azure infra (networking, App Service, AKS, etc.) unless the task specifically requires it. Don't propose full Azure architectures for what is a single agent + API surface.
- Use the Microsoft Learn MCP (`microsoft_docs_search` / `microsoft_docs_fetch`) to ground any Azure/Foundry claims in current docs rather than assuming from training data — pricing and API surfaces change frequently.

---

## Subagent Dispatch Preferences

When dispatching `Explore` subagents in this project, use the Sonnet model (pass `model: "sonnet"` on the `Agent` call) **only for simple code-location lookups** (finding a function, tracing where a file is used, locating a definition). Do **not** use this override for tasks that require precise extraction of numbers from CSVs, leaderboards, or metrics files — a same-prompt comparison against the default model showed Haiku fabricating Sharpe-ratio values while reading `experiment_leaderboard_history.csv` (wrong numbers, confirmed against the real file, while the surrounding narrative still read as plausible). For anything numeric/data-extraction-heavy, use the default model.

---

## Common Issues & Diagnostics

### Issue: Model not found in leaderboard

**Cause:** Leaderboard path mismatch or stale model references.

**Solution:**
```bash
# Verify leaderboard exists
ls -la data/experiment_leaderboard.csv

# Check ensemble config paths
python -c "import json; print(json.load(open('staging/models/ensemble_config.json', 'r')))"

# Regenerate leaderboard (slow)
python scripts/evaluate_sweep.py --root-dir .
```

### Issue: Dashboard shows 0% trade rate

**Cause:** Policy collapsed to cash; likely due to strict transaction costs or aggressive hold penalties.

**Solution:**
```bash
# Run with low-friction preset
python src/experiments.py --ticker <t> --reward-ignore-transaction-cost \
  --reward-turnover-penalty-scale 0.00 --reward-action-bonus-scale 0.02
```

### Issue: Large val/test accuracy gap (> 0.05)

**Cause:** Overfitting or regime shift between validation and test periods.

**Diagnosis:**
```bash
# Inspect individual seed drifts
python scripts/analyze_reward_divergence.py --plot
# → data/audit/divergence_dashboard.png
```

---

## Performance Tuning & Ablations

### Reward Shaping Knobs

Available in `experiments.py --reward-*` flags:

```python
--reward-mode                    # "legacy", "sharpe", "sortino"
--reward-hold-penalty-scale      # Penalty for Hold actions (default 0.01)
--reward-turnover-penalty-scale  # Penalty for frequent trading (default 0.01)
--reward-action-bonus-scale      # Bonus for action diversity (default 0.02)
--reward-ignore-transaction-cost # Exclude fees in reward (default False)
--reward-return-scale            # Weight on portfolio return (default 1.0)
--reward-direction-scale         # Weight on directional alignment (default 1.0)
--reward-clip                    # Symmetric reward clipping (default 10.0)
```

### Architecture Flags

```python
--binary-actions                 # Use Binary PPO (2 actions: Buy, Hold)
--use-stationary-features        # Log returns + normalized indicators
--use-cooldown-obs               # Include cooldown counter in observation
--use-action-masking             # sb3_contrib.MaskablePPO
--min-hold-bars N                # Minimum hold period (1 or 3)
```

---

## Key Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| stable-baselines3 | 2.x | SAC/PPO algorithms |
| gymnasium | 0.29+ | RL environment (replaces gym) |
| sb3-contrib | 2.x | MaskablePPO for action masking |
| pandas | 2.x | Data manipulation |
| numpy | 1.x | Numerical computing |
| torch | 2.x | PyTorch backend for SB3 |
| streamlit | 1.28+ | Dashboard UI |
| yfinance | Latest | Yahoo Finance data |
| scikit-learn | Latest | Signal metrics (confusion matrix, etc.) |

---

## Critical Files to Protect

| File | Why | Fallback |
|------|-----|----------|
| `staging/models/ensemble_config.json` | Canonical ensemble config | Manual re-entry (data loss) |
| `data/experiment_leaderboard.csv` | All model results | Regenerate via experiments (slow) |
| `data/experiment_snapshots/` | Training snapshots for replay | Recompute experiments |
| `.venv/` | Environment with deps | `pip install -r requirements.txt` |

---

## Common Commands Reference

```bash
# Setup
py -m venv .venv && .venv\Scripts\Activate.ps1 && pip install -r requirements.txt

# Dashboard
streamlit run src/dashboard/main.py --server.port 8501

# Experiments
python src/experiments.py --ticker nvda --binary-actions --seeds 3,13 --timesteps 80000

# Evaluation
python scripts/evaluate_sweep.py --ticker NVDA --label nvda-exp10 --promote

# Exit testing
python scripts/backtest_exit_rules.py --ticker amd --voting-method weighted

# Tests
pytest tests/ -v

# Export signals
python scripts/export_signals_for_dashboard.py
```

---

## References & Documentation

- **`context-map.md`** — Full architecture, data flow, dependencies
- **`PROJECT_STATE.md`** — Current status, promoted tickers, phase 3 plans
- **`README.md`** — Quick start guide, feature overview
- **`EXIT_SIGNAL_TODO.md`** — Phase 3 exit signal tasks
- **`REFINEMENT_TODO.md`** — Tuning & refinement work items
- **`docs/TRADING_DASHBOARD_WIRING.md`** — Web dashboard integration guide

---

## Session Notes

**For the next Claude session:**
- Check `PROJECT_STATE.md` first for current promotion status
- Verify `.venv` is active before running any Python scripts
- Always confirm model paths in `staging/models/ensemble_config.json` match leaderboard
- Use `pytest tests/ -v` before committing changes to verify no regressions
- When adding new features, test on a single seed before full sweep

