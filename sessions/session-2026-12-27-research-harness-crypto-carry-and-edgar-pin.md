---
title: Research Harness, Track 1 Crypto Carry Holdout Pass & Track 2 EDGAR Pin
date: 2026-12-27
status: completed
tags:
  - session-note
  - quant-research
  - crypto-carry
  - edgar-diff
  - research-harness
  - workstation-handoff
repos:
  - netteNz/reinforcement-learning-stocks
  - netteNz/trading-dashboard
head_commits:
  reinforcement-learning-stocks: 567ae40
  trading-dashboard: 7c3915e
prs:
  - reinforcement-learning-stocks#1
  - reinforcement-learning-stocks#2
  - reinforcement-learning-stocks#3
  - reinforcement-learning-stocks#4
  - reinforcement-learning-stocks#5
  - trading-dashboard#1
---

# Session Note — Research Harness, Crypto Carry Validation & EDGAR Pin (2026-12-27)

> [!abstract] Executive Summary
> This session transitioned `reinforcement-learning-stocks` from the **closed legacy single-stock Binary PPO track** (`0` tickers `production_ready: true`) into an **isolated, anti-overfit cross-sectional research platform (`src/research/`)**. We aligned skills across both repositories, built the multi-worker / dual-GPU research harness and TradeView v2 export contract, validated **Track 1 (`crypto_carry_v1` → `crypto_carry_v2`)** across 56 Binance USD-M perpetual futures — passing **3/3 dev gates** and clearing the **untouched single-shot 13-month holdout (`+1.595` net Sharpe vs `BTC -47.9%`, with a `-0.151` beta caveat)** — completed local pre-flight checks for **Track 2 (`edgar_diff_v1`)**, and pinned the repository roadmap on `main` (`567ae40`, PR #5).

Follows [[session-2026-12-10-s1-s3-conclusions]] and [[session-2026-12-11-fund-backtests-and-buyback-rule]]. See [[PROJECT_STATE]] and [[WORKSTATION_HANDOFF]] for live repository state and workstation onboarding.

---

## 1. PR & Commit Ledger

### `netteNz/trading-dashboard` (HEAD: `7c3915e`)

| PR / Commit | Scope | Key Changes & Verification |
|---|---|---|
| PR #1 (`7c3915e`) | Skill alignment | Fixed `.github/skills/quant-indicator-builder/SKILL.md` and `doc-handoff/SKILL.md`; synced byte-identical `.agents/skills/indicator-combo-builder/` and `.claude/skills/indicator-combo-builder/`; deleted stale `crypto-markets-scorecard`. Verified `pytest backend/tests -p no:cacheprovider -q` → **115 passed**. |

### `netteNz/reinforcement-learning-stocks` (HEAD: `567ae40`)

| PR / Commit | Scope | Key Changes & Verification |
|---|---|---|
| PR #1 (`ceb2b56`) | Skill audit | Aligned all 10 `.github/skills/` files to 2026-12-26 ground truth (`0` tickers `production_ready: true`). Archived 6 closed-track RL skills under `.github/skills/archive/` (`live-execution-analyst`, `quant-experiment-strategist`, `quant-refinement-engineer`, `reward-architect`, `strategy-refinement-analyst`, `wave-aware-refinement-fallback`). Retained 3 active skills: `backtest-auditor`, `environment-realism-auditor`, `ui-ux-signal-analytics`. |
| PR #2 (`ddbc2a1`) | Research harness | Built `src/research/` (`contract.py`, `validation.py`, `runner.py`), `scripts/run_experiment.py`, `experiments/_template/`, starter briefs (`crypto_carry_v1`, `edgar_diff_v1`), TradeView `schema_version: 2` signal export (`production_ready: false`), `Dockerfile.research`, cleaned `requirements.txt`, `requirements-research.txt`, `docs/WORKSTATION_HANDOFF.md`, and `tests/test_research_harness.py`. |
| PR #3 (`4157201`) | Track 1 Stage 1 (`crypto_carry_v1`) | Added `experiments/crypto_carry_v1/` (`fetch_data.py`, `spec.py`, `HYPOTHESIS.md`, `REPORT.md`, `leaderboard.csv`), `tests/test_crypto_carry_v1.py`, holdout rolling-warmup fix & `rebalance_step` subsampling in `src/research/runner.py`, and Blackwell `cu128` note in handoff docs. |
| PR #4 (`e4e1f28`) | Track 1 Stage 2 (`crypto_carry_v2`) + Rich CLI | Added backward-compatible risk engine fields (`tranche_days`, `inverse_vol_col`, `long_block_col`, `target_vol_ann`) to `src/research/`; built `experiments/crypto_carry_v2/` (`HYPOTHESIS.md`, `spec.py`, `REPORT.md`, `leaderboard.csv`) and `tests/test_crypto_carry_v2.py`; added Rich CLI leaderboard viewer (`src/research/display.py`, `--view-only`, shorthand `--exp`); fixed `--unlock-holdout` / `--export-dashboard` CLI shortcut bug. Verified `pytest tests -q` → **279 passed, 1 skipped**, 2 warnings. |
| PR #5 (`567ae40`) | Direction & pinned roadmap | Updated [[PROJECT_STATE]], [[HYPOTHESIS\|edgar_diff_v1/HYPOTHESIS.md]], [[WORKSTATION_HANDOFF]], `README.md`, and top status block of `CLAUDE.md`. Replaced stale May 2026 promoted-ticker table in `README.md` and pinned Track 2 (`edgar_diff_v1`) as the next open item. Verified `tests/test_research_harness.py -q` → **9 passed**. |

---

## 2. Isolated Research Architecture

```mermaid
flowchart LR
    D1["Binance Vision (USD-M Perps)"] --> S["ExperimentSpec (load_panel, compute_features, fit_predict)"]
    D2["SEC EDGAR REST API (10-K / 10-Q)"] --> S
    S --> CV["Purged & Embargoed Walk-Forward CV + Multi-Trial DSR"]
    CV -->|"Dev Gates Pass"| HV["Locked Single-Shot Holdout Vault (2025-11-01+)"]
    CV -->|"--view-only"| CLI["Rich CLI Leaderboard (display.py)"]
    HV -->|"--export-dashboard"| TV["TradeView v2 JSON (data/dashboard_signals/)"]
```

Design principles enforced across every experiment:
- **Zero contamination of legacy RL:** experiment branches never edit `staging/models/ensemble_config.json`; all exploratory exports emit `production_ready: false`.
- **Race-free multi-worker / dual-GPU sharding:** each worker writes `experiments/<exp_id>/shards/worker_<id>.csv` (gitignored); `--merge-shards` computes multi-trial Deflated Sharpe Ratio (`dsr_multi_trial`) across all trials.
- **Heavy data stays untracked:** `experiments/*/artifacts/` and `experiments/*/shards/` are gitignored; compact `leaderboard.csv`, `HYPOTHESIS.md`, `REPORT.md`, and `spec.py` are tracked.

---

## 3. Track 1 Deep Dive: `crypto_carry_v1` → `crypto_carry_v2`

### 3.1 Dataset & Integrity (`panel_1d.parquet`)

- **Source:** `data.binance.vision` USD-M perpetual futures (`2021-01-01` → `2026-11-30`).
- **Coverage:** `56/56` symbols, **`101,158` valid daily rows**, `100%` funding coverage, `99.6–99.9%` spot-perp basis coverage.
- **Zombie rows removed:** **`5,740` zero-volume bars** dropped via `quote_volume > 0 & count > 0`:
  - `FTTUSDT`: 1,477 dropped (valid end `2022-11-14`)
  - `WAVESUSDT`: 902 dropped (`2024-06-11`)
  - `OCEANUSDT`: 888 dropped (`2024-06-25`)
  - `FTMUSDT`: 693 dropped (`2025-01-06`)
  - `OMGUSDT`: 668 dropped (`2025-01-31`)
  - `SRMUSDT`: 560 dropped (`2022-11-15`)
  - `MKRUSDT`: 448 dropped (`2025-09-08`)
  - `ICPUSDT`: 82 · `RNDRUSDT`: 14 · `MATICUSDT`: 7 · `LUNAUSDT`: 1 (`2022-05-12`)

### 3.2 Stage 1 — `crypto_carry_v1` Key Findings (Holdout Locked)

Full readout: `experiments/crypto_carry_v1/REPORT.md`.

- **Best zero-parameter baseline (`carry_baseline`, `h = 3d`, `5/5` bps):**
  - `mean_ic = +0.0370` (hit rate `59.2%`, **positive 5/5 dev years**)
  - `gross_sharpe = +1.734`, `net_sharpe = +1.417`, `max_dd = -61.0%`, `avg_turnover = 1.10`, `cum_ret = +999.0%`
  - `dsr_single_trial = 0.9994`, **`dsr_multi_trial = 0.9264`** (`N = 15`, just shy of `0.95` gate)
- **Structural carry finding:** the funding-only leg (zero price movement) returned **`+258.3%`** cumulative (`gross SR +7.02`), positive every year while compressing over time (`~+47%/yr` in 2021–2022 → `~+20%/yr` in 2023–2024 → `~+14%/yr` annualized in 2025).
- **Why raw Ridge & XGBoost failed:** OLS on fat-tailed altcoin returns chased rare right-tail outliers, inverting signs on `vol_20d` (assigned `+0.0018` despite `-0.0742` univariate IC) and `ret_30d` (assigned `+0.0036` despite `-0.0086` IC), while burning `1.65–2.63×` turnover.
- **Dev-only alpha traps caught:**
  - `-vol_20d` (`IC -0.0742`) actually produced **`gross SR -0.72`, `DD -98.7%`** — right-skewed altcoin squeezes make Spearman IC lie about P&L. Dropped as alpha; kept positive `raw_vol_20d` strictly for inverse-vol sizing.
  - `-ret_7d` (`IC -0.0341`) actually produced **`gross SR -1.48`, `DD -99.5%`** — dropped as alpha.
- **Worst days root cause:** traced to `LUNA` (`2022-05-10/11`) and `FTT` (`2022-11-08`).
- **Orthogonal discovery:** **`taker_imbalance_7d`** delivered `gross SR +1.17` with `corr = -0.14` against funding.
- **Phase sensitivity:** shifting the 3-day rebalance anchor moved `net_sharpe` from `+1.42` (`DD -61.0%`) to `+1.60` (`DD -45.7%`), motivating overlapping tranche averaging in `v2`.

### 3.3 Stage 2 — `crypto_carry_v2` Dev Sweep (6 Trials, `5/5` bps, Holdout Locked)

Full readout: [[REPORT\|experiments/crypto_carry_v2/REPORT.md]].

| Trial | Composite | Tranche | Distress Guard | Vol Target | Mean IC | Gross SR | Net SR | Avg Turnover | Max DD | Multi-Trial DSR (N=6) | Gates |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`carry_taker_t3_vt15`** | `carry_taker` | 3d | Yes | **15%** | `+0.0245` | **`+2.050`** | **`+1.541`** | **0.278** | **`-21.1%`** | **`0.9817`** | **3 / 3 PASS** |
| `carry_taker_t3` | `carry_taker` | 3d | Yes | None | `+0.0245` | `+2.065` | `+1.606` | 0.462 | `-37.2%` | `0.9875` | 2 / 3 (DD) |
| `carry_taker_t7_vt15` | `carry_taker` | 7d | Yes | 15% | `+0.0245` | `+1.841` | `+1.474` | 0.198 | `-22.8%` | `0.9759` | 2 / 3 (SR) |
| `carry_invvol_t3` | `carry` | 3d | No | None | `+0.0212` | `+1.791` | `+1.371` | 0.418 | `-54.4%` | `0.9579` | 1 / 3 |
| `carry_basis_t3` | `carry_basis` | 3d | Yes | None | `+0.0254` | `+1.822` | `+1.308` | 0.495 | `-42.4%` | `0.9414` | 0 / 3 |
| `carry_distress_t3` | `carry` | 3d | Yes | None | `+0.0212` | `+1.663` | `+1.214` | 0.431 | `-54.1%` | `0.9128` | 0 / 3 |

**Attribution & dev robustness (`carry_taker_t3_vt15`):**
- Adding `+0.25 * taker_imbalance_7d` lifted `net_sharpe` from `+1.214` → `+1.606` and cut DD `-54.1%` → `-37.2%`.
- Adding lagged 15% vol-targeting (avg scale `0.562`, capped `1.0x`) cut DD `-37.2%` → **`-21.1%`** and turnover `0.462` → **`0.278`**.
- **Positive 5/5 dev years:** 2021 `+1.81`, 2022 `+1.52`, 2023 `+0.18`, 2024 `+2.26`, 2025 Jan–Oct `+2.38`.
- **Cost stress (continuous dev, `n = 1,736`):** 10 bp RT **`+1.86`** (`+417.5%`), 20 bp RT **`+1.60`** (`+306.9%`), 40 bp RT **`+1.09`** (`+151.6%`).
- **`BTC` beta:** `-0.034` (`corr = -0.101`).
- **Excl. `LUNA`/`FTT`/`SRM`:** `net_sharpe = +1.69`, `max_dd = -19.9%` (`+353.9%` cum ret).

### 3.4 Single-Shot Holdout Vault (`2025-11-01` → `2026-11-29`, 394 Unseen Days)

> [!success] Holdout Passed (Zero Retuning After Unlock)
> All **6/6 trials** printed **`+1.550` to `+2.227` net Sharpe** on the untouched 394-day holdout while **`BTC` fell `-47.9%`**. Pre-selected winner **`carry_taker_t3_vt15`** printed **`holdout_net_sharpe = +1.595`** (`+39.5%` net, `max_dd = -12.2%`, `holdout_IC = +0.0181`), beating its dev Sharpe (`+1.541`).

| Cost Tier (`carry_taker_t3_vt15`, Holdout) | Fee / Spread (bps) | RT (bps) | Gross SR | Net SR | Max DD | Turnover | Cum Ret (Net) |
|---|---|---:|---:|---:|---:|---:|---:|
| Maker | `2 / 3` | 10 bps | `+2.21` | **`+1.90`** | `-11.4%` | `0.347` | `+49.3%` |
| Baseline | `5 / 5` | 20 bps | `+2.21` | **`+1.59`** | `-12.2%` | `0.347` | `+39.5%` |
| Stressed | `10 / 10` | 40 bps | `+2.21` | **`+0.98`** | `-14.1%` | `0.347` | `+21.7%` |

Quarterly breakdown (`5/5` bps):

| Quarter | Net SR | Cum Ret (Net) | Max DD | `BTC` Return | `n` |
|---|---:|---:|---:|---:|---:|
| `2025Q4` | `+3.31` | `+19.8%` | `-8.9%` | `-20.0%` | 61 |
| `2026Q1` | `+1.33` | `+5.3%` | `-5.5%` | `-23.5%` | 90 |
| `2026Q2` | `+3.29` | `+15.6%` | `-4.0%` | `-12.1%` | 91 |
| `2026Q3` | **`-2.13`** | **`-9.0%`** | `-11.6%` | **`+39.1%`** | 92 |
| `2026Q4` | `+2.01` | `+4.9%` | `-2.6%` | `-30.4%` | 60 |

> [!warning] Honest Caveats & Production Risks
> 1. **Holdout beta drift:** `BTC` beta shifted from `-0.034` (dev) to **`-0.151`** (holdout, `corr = -0.323`, `avg_scale = 0.596`), losing `-9.0%` in the `2026Q3` risk-on rally (`BTC +39.1%`). Adding a 30d rolling `BTC`-beta hedge is the #1 upgrade for `crypto_carry_v3`.
> 2. **Fat tails:** dev kurtosis is `26.4` (even with `+0.81` skew).
> 3. **Execution / venue assumptions:** backtest assumes frictionless cross-margin without liquidation penalties or exchange outages; **Binance Futures is US geo-blocked**, requiring Hyperliquid / dYdX v4 validation before live capital (`production_ready` remains `false`).

---

## 4. Track 2 (`edgar_diff_v1`) Local Pre-Flight & Pinned Design

Full pinned specification: [[HYPOTHESIS\|experiments/edgar_diff_v1/HYPOTHESIS.md]].

### 4.1 Verified Local Hardware & LLM Environment (Windows)
- **GPU:** NVIDIA **RTX 5070 Ti (16 GB VRAM, Blackwell `sm_120`)**.
- **PyTorch (`.venv`):** **`torch 2.12.0.dev20260329+cu128`** (`cuda avail: True`). **Guard:** never overwrite with `cu124` (use `cu124` only on Ampere RTX 30-series workstations).
- **Local model env vars:** `HF_HOME = E:\llm-models\cache\huggingface`, `OLLAMA_MODELS = E:\llm-models\ollama`, `OLLAMA_HOST = 127.0.0.1:11434` (`OLLAMA_FLASH_ATTENTION = 1`, `OLLAMA_KV_CACHE_TYPE = q8_0`).
- **Ollama models already pulled:** `gemma4:12b` (8.0 GB), `qwen2.5-coder:14b` (9.0 GB), `gpt-oss:20b` (13 GB), `gemma4:26b-a4b-it-q4_K_M` (17 GB), `gemma4:26b` (17 GB), `deepseek-r1:8b` (5.2 GB).
- **Installed in `.venv`:** `numpy`, `pandas`, `scipy`, `scikit-learn`, `pyarrow`, `xgboost`, `httpx`, `bs4`, `yfinance`, `duckdb`, `rich`, `pytest`, `stable-baselines3`, `sb3-contrib`.
- **Not yet installed in `.venv`:** `transformers`, `safetensors`, `tokenizers`, `lxml`, `lightgbm`, `pydantic`.

### 4.2 Verified Live SEC EDGAR API Probe
- `https://www.sec.gov/files/company_tickers.json` → `HTTP 200` (`10,317` companies).
- `https://data.sec.gov/submissions/CIK0000320193.json` → `HTTP 200`, includes exact `acceptanceDateTime`, `form`, `accessionNumber`, `primaryDocument`.
- `https://www.sec.gov/Archives/edgar/data/<cik>/<acc_nodash>/<primaryDocument>` → `HTTP 200` (`AAPL` `10-Q` = `1.02 MB`, inline-XBRL `<ix:header>` present) **only with a compliant `User-Agent`** (`AppName/1.0 (contact@domain.tld)` — `@localhost` returns `HTTP 403`).

### 4.3 Pinned 3-Layer Ablation Design
- **Holdout vault:** `holdout_start = 2025-11-01` (aligned with `crypto_carry_v2`, locked until dev gates clear).
- **Layer 1 (Lexical / *Lazy Prices*):** TF-IDF cosine distance, Jaccard token diff, net length delta, risk-word delta.
- **Layer 2 (FinBERT):** `ProsusAI/finbert` (`bf16`) on RTX 5070 Ti (conditional on installing `transformers` + `safetensors` while keeping `cu128+` PyTorch intact).
- **Layer 3 (Local LLM):** `gemma4:12b` via Ollama JSON scoring (`risk_delta`, `guidance_tone`, `novelty`, `confidence`), cached resumably to gitignored `artifacts/llm_scores.jsonl`.
- **Alignment & CV:** `acceptanceDateTime` converted to `America/New_York` (`>= 16:00 ET` or non-trading day → next NYSE session close `t_eff`), same-form pairing (`10-K`↔`10-K`, `10-Q`↔`10-Q`), causal forward-fill `<= 95` calendar days, `horizon_days = 21`, `rebalance_step = 21`, `purge_bars = 22`, `embargo_bars = 21`, `fee_bps = 2.0`, `spread_bps = 5.0`.

---

## 5. Engineering Pitfalls, Bugs Caught & Gotchas

> [!bug]- 12 operational & quantitative bugs fixed/documented this session
> 1. **`gh` plugin bootstrap (`Get-FileHash` missing):** `pwsh` prepends PS 7's `Modules` ahead of Windows PowerShell 5.1's `Modules`. Fixed once with `$env:PSModulePath = "C:\Windows\System32\WindowsPowerShell\v1.0\Modules"`; `gh-2.103.3.exe` is now cached.
> 2. **Windows sandbox `.git/index.lock` & external HTTP blocks:** mutating `git` commands and external HTTP scripts require running outside the sandbox; always keep `git` and `gh` as separate commands.
> 3. **Holdout rolling-window cold-start bug (`runner.py`):** computing `compute_features(holdout_df)` truncated 30d rolling features on early holdout bars. Fixed by computing causal features on `concat([dev_df, holdout_df])` and slicing to `holdout_df` (regression test added).
> 4. **Overlapping multi-day forward return Sharpe distortion:** fixed via `rebalance_step` subsampling (`unique_ts[::step]`) and `periods_per_year = base_days / step`.
> 5. **Unpooled `urllib.request` TLS bottleneck (`fetch_data.py`):** ~11,900 fresh TLS handshakes took >300s. Replaced with per-thread keep-alive `httpx.Client` + `flush=True` → completed all 56 symbols in 4m40s.
> 6. **Pre-2022 headerless Binance Vision CSVs & zombie bars:** added `_has_header()` detection and `quote_volume > 0 & count > 0` filtering (removed 5,740 zombie rows).
> 7. **`scripts/run_experiment.py` merge-only shortcut bug:** when `shards/worker_0.csv` existed, `--unlock-holdout --merge-shards` skipped running the worker. Fixed with `and not args.unlock_holdout and args.export_dashboard is None`.
> 8. **Rich table truncation at 80 cols (`display.py`):** added adaptive `<120` col (7-col compact) vs `>=120` col (13-col wide) layout.
> 9. **`.gitignore` ignores `*_SUMMARY.md`:** always name tracked experiment readouts `REPORT.md`.
> 10. **SEC EDGAR `HTTP 403` on `@localhost` User-Agent:** requires compliant `AppName/1.0 (contact@domain.tld)` stored in gitignored `.env`.
> 11. **PowerShell `@copilot` splatting & Copilot quota:** bare `@copilot` broke flag parsing (needs `"@copilot"`), and Copilot review is currently out of quota so `pr-review-loop` is temporarily skipped.
> 12. **Blackwell `cu128+` vs Ampere `cu124` PyTorch:** never install `cu124` wheels into the local RTX 5070 Ti `.venv`.

---

## 6. Current Workspace & Verification State

- **Repositories:**
  - `reinforcement-learning-stocks`: `main` at `567ae40` (clean except 57 untracked local JSON exports in `data/dashboard_signals/` from `crypto_carry_v2` + this new session note).
  - `trading-dashboard`: `main` at `7c3915e` (clean).
- **Test suites run:**
  - `reinforcement-learning-stocks`: `pytest tests -q` → **279 passed, 1 skipped**, 2 warnings (post PR #4); `tests/test_research_harness.py -q` → **9 passed in 2.91s** (PR #5).
  - `trading-dashboard`: `backend/venv/Scripts/python.exe -m pytest backend/tests -p no:cacheprovider -q` → **115 passed**.
- **Persisted local scratch diagnostics** (outside repo): `diag_crypto_carry.py`, `diag_crypto_carry_v2.py`, `diag_holdout_v2.py` in the Antigravity session artifact directory alongside `walkthrough.md`.
- **Note on Ollama:** an Ollama server instance may still be listening on `127.0.0.1:11434`.

---

## 7. Next Steps & Resume Checklist

> [!todo] Ordered Open Items (Pinned on `main` @ `567ae40`)
> - [ ] **1. Resume Track 2 (`edgar_diff_v1`) local pilot** on a new branch `exp/edgar-diff-v1` after confirming Q1–Q3 in [[HYPOTHESIS\|experiments/edgar_diff_v1/HYPOTHESIS.md]]:
>   - [ ] **Q1:** Install `transformers` + `safetensors` into `.venv` for Layer 2 (`ProsusAI/finbert`, keeping `cu128+` PyTorch untouched), or run Layer 1 + Layer 3 (`gemma4:12b`) only?
>   - [ ] **Q2:** Pilot universe size — 50 diversified US stocks across 11 GICS sectors (~1,000–1,200 filings) vs 25 stocks (~500 filings)?
>   - [ ] **Q3:** Add compliant `SEC_USER_AGENT` (`AppName/1.0 (contact@domain.tld)`) to gitignored `.env`.
> - [ ] **2. Workstation scale-out (`3990X` + `3090 Ti` / `3080`, see [[WORKSTATION_HANDOFF]]):**
>   - [ ] `crypto_carry_v3`: add 30d rolling `BTC`-beta hedge toward `0.00` (fixing `2026Q3` short-beta bleed), expand to `--interval 4h` and 100+ USD-M perp pairs with GPU `rank:pairwise`.
>   - [ ] Scale `edgar_diff_v1` to 500+ tickers (14B–32B LLM on `3090 Ti`, FinBERT on `3080`).
> - [ ] **3. US-venue carry validation:** verify funding rates, margin rules, and slippage on **Hyperliquid** / **dYdX v4** (Binance Futures is US geo-blocked).
> - [ ] **4. TradeView (`trading-dashboard`) v2 UI integration:** surface `schema_version: 2` `research_metrics` and `rankings_<exp_id>.json` in the frontend (backend `/api/signals/<symbol>` already renders v2 JSONs).
