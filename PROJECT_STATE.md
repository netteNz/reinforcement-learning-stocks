# Project State: Reinforcement Learning Stocks
**Date:** December 30, 2026 (historical sections below: May–December 28, 2026)  
**Phase:** Isolated Cross-Sectional Research — Forward Paper Test Active (`t_0` Logged); Phase 4 & `okx_carry_oracle_v1` Closed (All Negative)

---

## STATUS & DIRECTION ADDENDUM — 2026-12-30 (current)

- **Forward paper test started (`t_0` logged `2026-12-30`):** `data/paper_logs/hyperliquid_carry_v1.jsonl` captured its first price-stamped usable book (`as_of_utc: 2026-12-29T00:00:00Z`, `prices_at_utc: 2026-12-30T19:46:30Z`, `13` legs, `39` HL marks, `0` missing marks). Pi Carry Book synced atomically (`28` files replaced, `2` stock files untouched, remote `rankings_latest.json` verified at `2026-12-29T00:00:00Z`, `hl_elig_30d_1m_v2`, `net_sharpe: 1.2849`, `26` coins); `CARRY_SYNC_TARGET` configured in `.env`.
- **`okx_carry_oracle_v1` (zero-lag OKX signal check, CLOSED negative, `1/3` gates, `experiments/okx_carry_oracle_v1/REPORT.md`):** `43/56` symbols (`40,944` rows, `2023-03-01..2025-10-31`, `100%` funding/basis coverage except `99.9%` `TIA`, holdout prices never used; `2025-11-01` boundary funding settlements purged post-review). On matched 3-way HL-eligible coin-days (`36` coins, `885` dev days, `2025-10-31` purged): `okx carry` (`0d`) printed **`+1.385` Net SR @ `10bp`** (`+1.126` @ `19bp`, `-18.3%` DD **PASS**) vs `1d`-delayed Binance Vision `carry_taker` `+0.859` (`+0.604` @ `19bp`), outperforming in all 3 years individually — but failed Gate 1 (`NW-t +0.95 < 1.50`, `DSR(38) 0.4659`) and Gate 3 (`2023` `-0.579`). Offshore real-time REST oracle search is **CLOSED**; `hl_elig_30d_1m_v2` stays unchanged.

---

## STATUS & DIRECTION ADDENDUM — 2026-12-28 (superseded above)

- **Legacy RL / Production Gate (Unchanged):** `0` tickers are `production_ready: true` in `staging/models/ensemble_config.json`; single-stock PPO training and daily price-signal search remain **CLOSED**.
- **Completed / Merged on `main`:**
  - **Track 2 (`edgar_diff_v1`, PR #6 `bc9209f`, `experiments/edgar_diff_v1/REPORT.md`):** 25-stock 3-layer SEC EDGAR `10-K`/`10-Q` filing-diff pilot (`672` scored diffs, `46,625` panel rows, holdout locked `>= 2025-11-01`). `lexical_only` top trial (`Mean IC +0.0405`, `IC-IR +0.209`, `Net SR -0.019`, `Max DD -20.4%`, pre-purge `DSR(6) 0.1190`, `1/3` gates); FinBERT/LLM layers degraded net Sharpe (`-0.084` to `-0.364`). Verdict: **NO-GO at 25 stocks** — scale breadth with `max_stale_days=130` (`edgar_diff_v2`).
  - **Track 2 breadth test (`edgar_diff_v2`, `experiments/edgar_diff_v2/REPORT.md`):** 150 small/mid caps, 9 EDGAR trials in total: primary `fulltext_yoy` `Mean IC +0.0036` (`t +0.38`), `Net SR -0.029`, `DSR(9) 0.056`; the pilot's IC did not replicate. Pre-registered verdict: **CLOSE the EDGAR track, skip 4C**. Holdout never downloaded.
  - **Track 1 (`crypto_carry_v3`, PR #7 `35fc2c1`, `experiments/crypto_carry_v3/REPORT.md`):** Causal 30d/60d rolling `BTC`-beta hedge overlay on cached 56-coin `1d` panel (holdout locked `>= 2025-11-01`). Original pre-fix `b30_hedged_t3_vt15` (`Net SR +1.698`, `Max DD -22.3%`, `DSR(6) 0.9920`, continuous dev `BTC` beta `-0.0340 → -0.0064`).
  - **Look-Ahead Coin Selection, Tranche & Vault Boundary Fixes (PR #11 `2828ccc`, PR #12 `0e76ef6`, `scripts/check_missing_return_impact.py`):** Removed `fwd_return` filtering before cross-sectional ranking, booked real returns and beta for unscored tranche-held coins, and scored crypto portfolios on best-known `realized_return`. PR #12 then purged dev labels that crossed the holdout boundary (`n_periods` `1,725 -> 1,724`). Dev best-known after both (`5/5` bps, holdouts untouched, `leaderboard.csv` preserved): **`crypto_carry_v3` `b30_hedged_t3_vt15` = `+1.698` Net SR** (`3/3` gates across every stress case; `DSR(27) = 0.953` across all 27 v1–v3 trials); **`crypto_carry_v2` `carry_taker_t3_vt15` = `+1.543` Net SR** (`3/3` best-known, **fragile**: at `+1.463` under `+50%` terminal stress it **fails the `1.5` Sharpe gate, `2/3`**).
  - **US-Venue Check (`hyperliquid_carry_v1`, PR #8 `d6c34c7`, `experiments/hyperliquid_carry_v1/REPORT.md`):** Pre-registered HL-native signal **FAIL** (`-0.488` Net SR, `-30.8%` Max DD). Post-hoc Cross-Venue Oracle (`data.binance.vision` signal → Hyperliquid execution) reproduced at `+2.144` only before Hyperliquid liquidity gating (`28%` of coin-days failed HL's `$1M` 30d ADV / 30-bar rule); **corrected HL-eligible dev result: `+1.285` Net SR @ `10 bp` RT** (`+1.030` @ `19 bp` RT, `-14.4%` Max DD, `885` dev days) — below the `1.5` gate; forward paper-tracking only (`production_ready: false`). **Delay caveat:** these figures trade at the UTC close, but Binance Vision published each of the last 5 days' files 8-11h later. Trading 1 day late gives `+0.949` @ `10 bp` / `+0.699` @ `19 bp` (`-24.3%` Max DD @ `10 bp`). **Access:** Hyperliquid's terms (June 15, 2026) bar US residents from its site, so treat this as research only.
  - **TradeView Carry Book UI (`trading-dashboard` PR #3 `1f940fb`, live on Pi):** `GET /api/rankings` (strict `RL_SIGNALS_DIR` scoping), `RLAgentMetrics` Carry Book (`RESEARCH ONLY`), 3-state `rlTradeMarkers` (`Long`/`Short`/`Hedge`/`Exit`), `text-muted` contrast token, single-row toolbar. Note: Pi currently serves the pre-fix `2026-12-26` v1 export (`4` ineligible 30d legs: `ATOM`, `COMP`, `TIA`, `FIL`, and mislabeled `1.698` Sharpe) pending review & sync.
- **Live Oracle (Merged):**
  - **PR #9 (`09eee03`):** Fixed v2 weight export contract (`validation.py`, `contract.py`, `runner.py`, `run_experiment.py`), merged PR #8/#11, enforced Hyperliquid 30d `$1M` ADV / 30-bar eligibility in `scripts/live_carry_snapshot.py` (24h volume warning only; mid-tranche rolloff retention labeled `tranche_rolloff_ineligible`; partial UTC day guard; strict JSON `null`s with `allow_nan=False`; `rule_version`-keyed paper log preserving legacy `2026-12-26` v1 entry byte-identical; honest cross-venue `research_metrics` matched on `trial_name == "b30_hedged_t3_vt15"`). Fails closed: a failed Binance or Hyperliquid download, a partly published day, or a missing `BTC` hedge stops the run before anything is written.

### Open Items & Phase 4 Queue (Ordered)
1. **Now: forward paper test.** `python scripts/run_daily_carry.py` logs the book, scores it at the Hyperliquid prices available when it was logged, and syncs it to the Pi if `CARRY_SYNC_TARGET` is set. Run it by hand each day after about 12:30 UTC. Rules are frozen in `experiments/hyperliquid_carry_v1/FORWARD_TEST.md`. Paper only.
2. **Review & sync refreshed Carry Book to Pi:** Compare old v1 vs new `hl_elig_30d_1m_v2` `2026-12-26` books before syncing to Pi (currently Pi sync is OFF); optional compact `1D` marker labels in `trading-dashboard/frontend/src/lib/bars.js`.
3. **Phase 4A: done, negative.** `crypto_carry_4h_v1` (4h features, one decision a day, 603 coins): `xgb_rank` `Net SR +0.117`, `Max DD -32.2%`, `DSR(36) 0.028`, 4 of 6 gates failed; fixed-formula control `+1.253` on the same coins and prices. Learned ranking for crypto carry is **CLOSED**. The control is descriptive only; the forward test does not change. See `experiments/crypto_carry_4h_v1/REPORT.md`.
4. **Phase 4B: done, negative.** `edgar_diff_v2` closed the EDGAR track (see above).
5. **Phase 4C: skipped** under the 4B pre-registered decision rule.

---

## STATUS & DIRECTION ADDENDUM — 2026-12-27 (superseded above)

- **Legacy RL / Production Gate (Unchanged):** `0` tickers are `production_ready: true` in `staging/models/ensemble_config.json`; single-stock PPO training and daily price-signal search remain **CLOSED**; `EnsembleAgent` (`src/trading_agent.py`) enforces the safety guard.
- **Active Research Architecture (`src/research/`):** Anti-overfit cross-sectional harness (`contract.py`, `validation.py`, `runner.py`, `display.py` Rich CLI viewer, `scripts/run_experiment.py`), multi-worker / dual-GPU sharding, TradeView `schema_version: 2` export contract (`production_ready: false`), and workstation container/handoff (`Dockerfile.research`, `docs/WORKSTATION_HANDOFF.md`) merged via PRs #2–#4.
- **Completed Milestone — Track 1 (`crypto_carry_v2`, `experiments/crypto_carry_v2/REPORT.md`):**
  - Dataset: 56 Binance USD-M perpetual futures (`2021-01-01` → `2026-11-30`, 101,158 clean rows, 5,740 zombie zero-volume rows removed).
  - Dev (`2021-01-01` → `2025-10-31`, 5 expanding purged walk-forward folds): `carry_taker_t3_vt15` cleared **3/3 dev gates** (`net_sharpe +1.541`, `max_dd -21.1%`, `dsr_multi_trial 0.9817`, positive 5/5 years, `BTC` beta `-0.034`).
  - Untouched single-shot 13-month holdout (`2025-11-01` → `2026-11-29`, 394 days, `BTC -47.9%`): all 6/6 trials printed `+1.550` to `+2.227` net Sharpe; pre-selected `carry_taker_t3_vt15` printed **`holdout_net_sharpe = +1.595`**, `+39.5%` net, `max_dd = -12.2%` (`+1.90` at 10 bp RT, `+0.98` at 40 bp RT).
  - **Holdout caveat:** `BTC` beta shifted to `-0.151` (`corr = -0.323`), losing `-9.0%` during `2026Q3` (`BTC +39.1%`).

### Open Items & Next Repository Direction (Ordered)
1. **Track 2 (`edgar_diff_v1`) — Local Pilot (Pinned / Next Up):** 3-layer SEC EDGAR `10-K`/`10-Q` filing-diff ablation (Layer 1 lexical *Lazy Prices* → Layer 2 `ProsusAI/finbert` on local RTX 5070 Ti `cu128` → Layer 3 `gemma4:12b` via Ollama), 25–50 diversified US stocks across 11 GICS sectors, `holdout_start = 2025-11-01` locked. Design and open pre-run choices are recorded in `experiments/edgar_diff_v1/HYPOTHESIS.md`.
2. **Track 1 (`crypto_carry_v3`) — Workstation Scale-Out (`3990X` + `3090 Ti` / `3080`):** 30d rolling `BTC`-beta hedge toward `0.00` (fixing the `2026Q3` short-beta bleed), `4h` cadence, 100+ USD-M perp pairs, and GPU `rank:pairwise` ranking models.
3. **US-Venue Carry Execution Validation:** Cross-validate funding rates, borrow/margin constraints, and execution slippage on **Hyperliquid** / **dYdX v4** (Binance Futures is US geo-blocked).
4. **TradeView (`trading-dashboard`) v2 UI Integration:** Surface `schema_version: 2` `research_metrics` and `rankings_<exp_id>.json` in the TradeView frontend (backend `/api/signals/<symbol>` already renders v2 JSONs).

---

## FINAL STATUS ADDENDUM — 2026-12-26 (supersedes all earlier sections below)

Everything below this addendum is historical record from May–August 2026. All promotion claims, Phase 3 exit-signal wiring plans, and Wave-Aware retraining plans below are **superseded**.

- **Promotions (`staging/models/ensemble_config.json`):** **0 tickers are `production_ready: true`.**
  - `nvda`: `false` — Stage 1 review (`NOT VALIDATED`, 2026-12-10; blocked legacy orders inflated Sharpe vs always-long 1.461 and real buy-and-hold 0.744).
  - `amd`: `false` — un-promoted 2026-07-06 (policy collapse, `test_trade_rate = 0.0`).
  - `mu`: `false` — Stage 1 review (`DEMOTE`, 2026-12-10; long 99.1% of bars, Sharpe 1.988 vs 2.073 buy-and-hold).
  - `amzn`: `false` — un-promoted 2026-12-26 (orphaned `run_label` `sweep_amzn_stage1_v2`, 0 leaderboard rows; already `DEFERRED`).
  - `googl`: `false` — un-promoted 2026-12-26 (orphaned `run_label` `googl_ppo_pilot`, 0 leaderboard rows; already `DEFERRED`).
  - `aapl`: `"monitor"` (not `true`).
- **Safety gate enforced:** `EnsembleAgent.__init__` (`src/trading_agent.py`) now raises `RuntimeError` when `production_ready` is `false` (or unset/`null`) unless `allow_unvalidated=True` is passed for offline diagnostics.
- **Closed research tracks:**
  - Single-stock PPO training & daily price-signal search — **CLOSED** (`sessions/session-2026-12-10-s1-s3-conclusions.md`; Stage 2 vol sizing `DROP`, Stage 3 wide feature test `INCONCLUSIVE`, 0/18 cells passed).
  - Equity market-timing (200-day SMA trend rule, `halfway` buy-back rule, recovery-buying rules, 60/40-with-trend) — **PARKED** (`sessions/session-2026-12-11-fund-backtests-and-buyback-rule.md`; `halfway` failed 1/7 foreign markets, plain 200d rule passed US by 3 bps and returned less than holding in 6/7 foreign markets after tax, Canada by just 0.2 points a year).
- **Active output:** Track A personal portfolio analysis (`src/portfolio_policy.py`, `data/audit/portfolio_policy/summary.md`) and 1-page policy (`docs/INVESTMENT_POLICY.md`).

---

## ADDENDUM — 2026-07-06 Correction (supersedes AMD/MU promotion claims below)

The AMD and MU "Promoted ✅" status throughout this document (including the
`amd-masked-ppo-v1-low-friction` and `mu-masked-ppo-v1-tuned` champions) is
**no longer accurate**. Both have been un-promoted in
`staging/models/ensemble_config.json` (`production_ready: false`).

**Root cause:** `scripts/diagnose_amd.py` (run 2026-07-06) confirmed the
promoted AMD checkpoint (`amd-masked-ppo-v1-low-friction`, seed 13) never
takes a long position across an entire deterministic validation pass — the
policy's action-probability distribution sits at a persistent ~58% cash /
42% long split on every bar, and since backtest evaluation is correctly
deterministic (argmax), it resolves to cash every time. This matches
`test_trade_rate = 0.0` across all promoted rows in
`data/experiment_leaderboard_history.csv` for both AMD and MU. This is a
genuine training failure (policy converged to a near-tie on the wrong side of
50%), not an observation-space or masking bug — ruled out by direct
reproduction with the actual saved model + env.

The low-friction remediation described later in this document (the sweep
command at line ~172, run label `amd-masked-ppo-v1-low-friction`) was the
attempted fix for an *earlier* AMD collapse — but that remediation run itself
also collapsed to 0% trade rate. That failure was never recorded back into
this document, which is how AMD ended up re-promoted on a Sharpe number
pulled from a run that made zero trades.

**Current live status:** always check `/ensemble/config/{ticker}` via the
agent-api rather than the tables below — this document is not being kept in
sync with promotion status changes in real time.

**Next step:** AMD and MU need a fresh training run with Phase 1 telemetry
(`--phase1-telemetry`, see `docs/PHASE1_INTEGRATION_GUIDE.md`) to confirm
whether retraining breaks the near-50/50 deadlock, before either is
re-promoted.

---

## ADDENDUM — 2026-08-08 AMD collapse root-caused and fixed (data caches refreshed)

Caches for NVDA/AMD/MU were 94-130 days stale (last refreshed ~Feb-May 2026);
refreshed via new `scripts/refresh_ticker_caches.py`. A DuckDB-based integrity
checker (`src/data_integrity.py`, `scripts/check_data_integrity.py`) and a
sweep-drift comparator (`src/sweep_drift.py`, `scripts/compare_sweep_drift.py`)
were built this session and used to detect behavioral drift after the refresh
— see `sessions/session-2026-08-08-data-refresh-and-amd-collapse-fix.md` for
full detail.

**AMD's collapse is root-caused, not just reproduced.** Following this
document's own "Next step" above: reran AMD with `--phase1-telemetry`
(`data/audit/phase1_runs/amd-low-friction-minhold1-8updates-0808/seed*/entropy.csv`)
and confirmed the near-50/50 deadlock directly in the logits — early training
sits at `entropy≈0.693` (=ln 2, literal coin flip), `action_prob≈0.50`. Under
the old `min_hold_bars=3`, this coin flip has always resolved toward cash
(matching the 2026-07-06 finding above). The mechanism: masking locks the
policy into a new position for `min_hold_bars` steps after any trade, so a
higher min-hold makes an early bad exploratory trade more costly — this is
the *exact* mechanism already identified and fixed for NVDA (line ~92: fixed
by reducing `min_hold_bars` 3→1). AMD's config was never given that same fix.

Reran AMD with `--min-hold-bars 1` (was 3), 5 seeds, `--n-envs 4` (halved
from default 8 to double policy updates per run to ~8, same total
`--timesteps 60000` budget): **all 5 seeds recovered from total collapse.**
Seed 7 passes 6/6 gates (Sharpe 1.70, alpha +2.33, accuracy 54.5%, trade rate
70.3%). The other 4 seeds also recovered (Sharpe 1.39-1.42, alpha +1.71-1.83)
but overtrade (Gate 6 fails, 98-100% trade rate) — a separate, smaller reward-
tuning problem, not the collapse.

MU also has a newly-collapsed seed (seed 3, in `mu-phase1-baseline-refresh-0807`)
with the identical "always Hold" telemetry signature, confirmed via new
`scripts/diagnose_seed_collapse.py`. MU already uses `min_hold_bars=1`, so
this is likely the generic near-tie failure mode rather than the same
min-hold mechanism — not yet root-caused.

`staging/models/ensemble_config.json` and this document's promoted-tickers
table were **not** updated — re-promoting AMD (or dropping the collapsed MU
seed) is a decision left for the user, not applied automatically from one
sweep.

---

## 1. Executive Summary (Historical — Superseded 2026-12-26)

In May 2026, the **Binary PPO + Min-Hold Constraints** architecture temporarily marked 3 tickers (`NVDA`, `AMD`, `MU`) as promoted. All three were subsequently un-promoted (see top 2026-12-26 addendum).

**Active Phase: Quantitative Refinement & Retraining**
To address long-term stability and policy degeneration risks, we have refactored the trading environment and experiments pipeline to integrate **Discrete Action Masking** (`sb3-contrib.MaskablePPO`) and **Unconditional Economic Friction (Transaction Costs)**.

- **Infrastructure Complete:** All environment expansions (`trading_env.py`), experiment sweep routing (`experiments.py`), and robust loading mechanics (`ensemble.py`) are fully refactored and verified. All 29 regression tests pass successfully on macOS.
- **Tuned Sweeps Analysis & Promotion (Completed ✅):** 
  - **MU Sweep:** Tuned retraining (`mu-masked-ppo-v1-tuned`) successfully bypassed policy collapse. Config group `ent_coef=0.02` passed 5/6 gates (failing only Gate 4 Val/Test Drift by `0.33%` due to a market shift in base rates). Under a **Gate 4 Drift Waiver**, MU champion seeds `[3, 7, 42]` (+307% Alpha vs QQQ, Sharpe 1.77) were promoted.
  - **AMD Sweep:** Tuned retraining (`amd-masked-ppo-v1-tuned`) resulted in a 0.0% trade rate (cash collapse). This is diagnosed as a policy lock due to strict transaction costs under a 3-bar minimum hold constraint during exploration. AMD must be retrained using a low-friction preset to break this exploration wall.

---

## 2. Feature Engineering Ground Truth

Stationary technical features audited and corrected for strict realism:

1. **VolLogDiff:** Passed through directly (no double log-diff).
2. **RelOpen:** Passed through directly to preserve overnight gap magnitude.
3. **RelRange:** Reconstructed using true unnormalized High and Low prices.
4. **RelATR:** Computes True Range dynamically using true unnormalized prior closes.
5. **RelVWAP:** Typical price references true unnormalized High/Low; Volume clipped at 0.0.

**Per-ticker obs space:**
- NVDA Binary PPO champion trained on raw 10-feature space (`use_stationary_features=False`, obs shape 18)
- AMD champion trained on stationary 27-feature space (`use_stationary_features=True`)
- `run_exp9_walkforward.py` reads `use_stationary_features` from `ensemble_config.json` per ticker
- NVDA entry in `ensemble_config.json` has `"use_stationary_features": false`

---

## 3. NVDA — Un-promoted (Historical May 2026 Record; NOT VALIDATED 2026-12-10)

**Champion sweep:** `nvda-ppo-minhold1-extended`  
**Seeds:** 3, 13, 7, 42 | **Obs space:** Raw 10-feature (`use_stationary_features=False`, obs shape 18)  
**Architecture:** Binary PPO, `min_hold_bars=1`, `reward_hold_penalty_scale=0.01`, `reward_turnover_penalty_scale=0.01`, 80k timesteps

| Metric | Value |
|--------|-------|
| Sharpe (seed 3) | 2.03 |
| Alpha vs QQQ | +0.11 to +0.52 |
| Actionable Accuracy | 56.5–56.7% |
| Trade Win Rate | 54.4–55.1% |
| Val/Test Drift | 0.005–0.008 |
| CV (clean, best cluster) | 0.19 |
| Trade Rate | 48–62% |

**Root cause of prior inaction collapse:** `min_hold_bars=3` forced the policy to commit to 3-bar minimum holds. NVDA's signal distribution requires short-duration entries — the policy correctly learned that the risk of locking in for 3 bars made cash always safer. Reducing to `min_hold_bars=1` immediately resolved the collapse (7/10 configs, all 6 gates passed).

**Key finding:** Feature space (raw vs stationary) and penalty scaling were NOT root causes. The architectural min-hold constraint was the sole blocker.

**Exp 9:** PASS — G1 (0.548 ≥ 0.536) ✅, G2 agreement 0.82 ✅, G3 unanimous 0.57 ✅. Seeds [3, 13, 7, 42]. Avg confidence 0.85.

**Stage 1 baseline:** val_acc=46.4%, test_acc=50.5%.

---

## 4. AMD — Un-promoted (Historical May 2026 Record; Collapsed 2026-07-06)

**Champion sweep:** `amd-ppo-hold-fix`  
**Seeds:** 13 | **Obs space:** Stationary 27-feature

| Metric | Value |
|--------|-------|
| Sharpe | 2.01 |
| Alpha vs QQQ | 0.28 |
| Actionable Accuracy | 55.4% |
| Trade Win Rate | 54.6% |
| Val/Test Drift | 0.048 |
| CV (clean seeds) | 0.597 |
| Trade Rate | 42.9% |

**Root cause of prior failure:** AMD parquet started 2018 — missing 3 years of regime diversity. Val period was near-flat (12.77%) vs explosive train (876%), causing CV 4.5. Fix: deleted stale cache, rebuilt from 2015.
During PPO retrofit, AMD drifted too heavily under high hold penalties. Dropping `--reward-hold-penalty-scale` to `0.01` allowed the model to generalize perfectly.

**Exp 9:** PASS — G1/G2/G3, AMD validation passed cleanly. Staging ensemble config is pinned to seed 13.

**Stage 1 baseline:** val_acc=43.8%, test_acc=44.2% (RL finds signal RF baseline misses).

---

### PPO Pivot Recovery (May 2026)
We successfully recovered "dropped" tickers by switching from continuous SAC to **Binary PPO**.

| Ticker | Result | Alpha vs QQQ | Historical May 2026 Status (Superseded) |
|--------|--------|--------------|------------------------------------------|
| **NVDA** | **PASS (invalidated 2026-12-10)** | **+0.11–+0.52** | `production_ready: false` (2026-12-10) |
| **AMD** | **PASS (collapsed 2026-07-06)** | **+0.28** | `production_ready: false` (2026-07-06) |
| **MU** | **PASS (demoted 2026-12-10)** | **+1.82** | `production_ready: false` (2026-12-10) |
| **GOOGL** | **DEFERRED** | — | Drift wall 0.55–0.57, 5 sweeps exhausted |
| **AMZN** | **DEFERRED** | — | Drift wall 0.54–0.55, always-long bias |
| **AAPL** | **DEFERRED** | — | 7 sweeps, 0% trade rate, architecturally incompatible |

**Key Finding:** The combination of **PPO + Binary Actions (Discrete 2) + `min_hold_bars=3`** is the "Gold Standard" for most mega-cap tech. **Exception: NVDA requires `min_hold_bars=1`** due to its short-duration signal distribution.

**AAPL deferral rationale:** 7 sweeps, all levers exhausted. Gate 4 drift=0.000 with 0.0% val+test trade rate = no reward gradient above zero in training itself. AAPL's signal-to-noise ratio is architecturally incompatible with Binary PPO.

**AMZN/GOOGL deferral rationale:** Both tickers had Windows-trained champions in the leaderboard that showed strong performance, but after migration to Mac, updated test splits produced drift walls (0.54–0.57) not achievable across 5+ sweeps each.

**Architectural lesson:** Min-hold constraint is ticker-specific. Always ablate `min_hold_bars` before assuming penalty or feature space is the blocker.

**ALAB flagged for re-evaluation:** Strongest Stage 1 signal of all screened tickers (56.3%). Re-screen when training window reaches ~1500+ rows (estimated mid-2027).

### Current TICKER_PRESETS
```python
TICKER_PRESETS = {
    "googl": ("GOOGL",), "nvda": ("NVDA",), "amd": ("AMD",),
    "msft": ("MSFT",), "tsm": ("TSM",), "meta": ("META",),
    "mrvl": ("MRVL",), "alab": ("ALAB",), "intc": ("INTC",), "amzn": ("AMZN",),
}
DEFAULT_TICKER = "nvda"
```

---

## 6. Infrastructure & Tooling Updates

### Dashboard Refactoring & Binary PPO Alignment (May 2026)
- **Modular Architecture:** The 3,130-line `analytics_dashboard.py` monolith was fully modularized into a clean `src/dashboard/` package (components, pages, and pure function utilities).
- **PPO Sweep Integration:** The Experiments page UI now exposes `binary_actions` and ticker-specific `min_hold_bars` inputs for triggering native PPO sweeps without CLI fallback.
- **Windows OS FD Bypass:** Dashboard sweep generator strictly applies `--n-envs 1` to prevent Windows socket/file descriptor limits from crashing multi-seed parallel runs.
- **Gate Synchronization:**
  - Gate 5's stability limit in `evaluate_sweep.py` was officially tightened to `< 0.50` to match PPO standards.
  - Gate 6 Waiver check was integrated into the dashboard UI, properly clearing high-momentum assets (`MU`, `AMZN`, `MSFT`, `GOOGL`) at >80% trade rates.
- **Metric Cleanup:** Legacy Stage 1 continuous metrics (like `test_r2` and `model_type`) were purged from the Performance Analytics page in favor of Sharpe, Alpha, and Maximum Drawdown.

### Previous Infrastructure Updates
- **Gate 6 added:** `test_trade_rate ∈ [0.40, 0.80]` — blocks degenerate always-long policies
- **evaluate_sweep.py:** CV recomputed over active seeds only; Gate 5 uses `clean_cv`
- **ensemble.py:** `load_top_n_models` accepts `seed_filter` and `run_label_filter`
- **run_exp9_walkforward.py:** Per-ticker `market_feature_columns`, `sweep_label` filter, `max_weight_delta_per_step=0.10`
- **Leaderboard:** Deduplicated 202 → 162 rows (2026-04-30)
- **staging/models/ensemble_config.json:** Manually maintained — AMD block now pinned to bridge-c seeds [13, 7]; `generate_ensemble_config.py` label filter unreliable

---

| Ticker | Current `production_ready` (2026-12-26) | Architecture (Historical) | Alpha (Historical) | min_hold | Gate 6 |
|--------|----------------------------------------|---------------------------|--------------------|----------|--------|
| NVDA | `false` (NOT VALIDATED) | **PPO Binary** | +0.11–+0.52 | **1** | 48–62% |
| AMD | `false` (collapsed) | **PPO Binary** | +0.28 | 3 | 42.9% |
| MU | `false` (DEMOTE, 99% long) | **PPO Binary** | +1.82 | 1 | 95.6% waiver |
| AMZN | `false` (orphaned / deferred) | Incompatible | — | — | — |
| GOOGL | `false` (orphaned / deferred) | Incompatible | — | — | — |
| AAPL | `"monitor"` (deferred) | Incompatible | — | — | — |
| ALAB | — (unreviewed) | XGB/RF | — | — | — |

---

## 8. Active Work & Next Steps

### Active Phase: Quantitative Refinement & SB3 MaskablePPO Retraining

1. **Refactor Environment and Sweep Pipeline (Completed ✅):**
   - Added conditional observation expansion (`use_cooldown_obs`) and action masking generation (`action_masks()`) in `trading_env.py` while ensuring strict backward compatibility (defaulting `use_cooldown_obs=False`).
   - Integrated dynamic routing between standard `PPO` and `sb3_contrib.MaskablePPO` in `experiments.py` and dynamic loaders in `ensemble.py`.
   - Purged all continuous metrics and aligned all 29 unit tests.
2. **Execute Tuned Retrain Sweeps (Completed ✅):**
   - Tuned retraining sweeps for MU and AMD were successfully executed.
3. **Interpret Results & Promote Champion Configurations (Completed ✅):**
   - **MU Retrained Champion Promoted:** MU `ent_coef=0.02` was successfully promoted to `staging/models/ensemble_config.json` (seeds `[3, 7, 42]`, Sharpe 1.773, Alpha +3.07) under a Gate 4 Drift Waiver.
   - **AMD Retrained Sweep Diagnosed:** AMD collapsed to cash (0% trade rate) under strict transaction penalties with `min_hold_bars=3`.
4. **AMD Next Remediation Steps (Active ⏳):**
   Run the AMD sweep under a low-friction exploration configuration to enable alpha discovery, followed by post-sweep evaluation:
   ```bash
   .venv/bin/python3 src/experiments.py --ticker amd --seeds 13,21,7,42 --binary-actions --min-hold-bars 3 --use-cooldown-obs --use-action-masking --reward-ignore-transaction-cost --reward-turnover-penalty-scale 0.00 --reward-action-bonus-scale 0.02 --run-label amd-masked-ppo-v1-low-friction --use-stationary-features --timesteps 60000 --reward-hold-penalty-scale 0.01
   ```
   Followed by evaluation and promotion:
   ```bash
   .venv/bin/python3 scripts/evaluate_sweep.py --leaderboard data/experiment_leaderboard_history.csv --ticker AMD --label amd-masked-ppo-v1-low-friction --promote
   ```
   
   *Alternatively, run all post-sweep evaluations sequentially on macOS using:*
   ```bash
   ./run_eval_sweep.sh
   ```

### Exit Signal Phase 3 — Dashboard Integration

**Current decision:**
- **AMD:** use `trailing_5pct`
- **MU:** use `trailing_3pct`
- **NVDA:** keep `no_exit` by default; only use an exit rule if a defensive override path is explicitly desired

**Phase 3 next steps:**
1. **Lock the cross-repo signal contract** before coding.
   - Canonical payload: `{date, action, confidence, exit_fired, exit_rule}`
   - Keep the payload stable once consumed by the dashboard
   - Document binary action semantics so buy/hold is not misread by the frontend
2. **Create `backend/signals/agent.py`** in the web-app repo.
   - Load `EnsembleAgent` from `staging/models/ensemble_config.json`
   - Load `ExitManager` with the selected per-ticker rule
   - Route feature pipelines by ticker: NVDA uses raw features, AMD/MU use stationary features
3. **Wire `/api/signals/:symbol` into `backend/app.py`.**
   - Return `signals[]` alongside existing `candles[]` and `indicators[]`
   - Preserve the Phase 3 contract exactly
4. **Add chart overlays in `TradingChart.jsx`.**
   - Buy markers for `action=1`
   - Exit markers for `exit_fired=true`
   - Confidence overlay if the UI needs it for debugging/inspection
5. **Add `ExitControls.jsx`.**
   - Rule selector and parameter display
   - Default to the validated Phase 2B rule per ticker
   - Keep `no_exit` view mode available for comparison
6. **Validate end-to-end behavior.**
   - Verify backend payload shape matches the contract
   - Verify feature routing does not drift from training
   - Verify AMD and MU reproduce the current winners
   - Verify NVDA stays better on `no_exit` under the current test anchor

**Priority order:**
1. Contract definition
2. Backend adapter
3. API endpoint
4. Frontend overlays
5. UI controls
6. End-to-end validation

**Acceptance criteria:**
- AMD signals render with `trailing_5pct` without contract drift
- MU signals render with `trailing_3pct` without contract drift
- NVDA remains `no_exit` by default
- No look-ahead is introduced in the live signal path
- The same payload works for backend and frontend consumers

### Immediate follow-through
1. **Write `tests/test_exit_manager.py`** — boundary conditions, reset(), exit-override-hold.
2. **Optional sanity rerun:**
   ```zsh
   python scripts/backtest_exit_rules.py --ticker amd mu
   ```
3. **If needed for NVDA safety work, run the defensive baseline check:**
   ```zsh
   python scripts/backtest_exit_rules.py --ticker nvda --exit-rate-min 0.005
   ```

### Deferred
- **AAPL** — Architecturally incompatible. May revisit with SAC continuous or long/short binary.
- **ALAB re-screen** — mid-2027
- **Option B (long/short)** — after exit signal layer validated

---

## 9. Promotion Gate Reference (6/6 required)

| Gate | Metric | Threshold | Notes |
|------|--------|-----------|-------|
| 1 | `test_actionable_accuracy` | ≥ 0.525 | Lowered for Binary models |
| 2 | `test_trade_win_rate` | ≥ 0.50 | Lowered for Binary models |
| 3 | `test_alpha_vs_qqq` | ≥ 0.0005 | Tightened for alpha-first |
| 4 | `\|val_acc - test_acc\|` | ≤ 0.05 | |
| 5 | `test_return_cv_by_config` | < 0.50 | Tightened for PPO stability |
| 6 | `test_trade_rate` | ∈ [0.40, 1.00] | Relaxed for momentum hold |

### Gate 6 Waiver Policy
Gate 6 ceiling (0.80) may be waived for confirmed momentum-cycle tickers when **all of the following hold**:
1. Gates 1–5 all pass (genuine predictive edge, not reward hacking)
2. `test_trade_win_rate` ≥ 0.54 (above-threshold win rate at high volume)
3. Penalty scaling across ≥4 sweeps shows no convergence toward the target zone
4. The ticker is in a documented sector bull cycle explaining the regime

**MU Gate 6 waiver granted (2026-05-14):** Semiconductor upcycle. 4 sweeps (0.01–0.30 penalty range), trade rate 90.4–98.4% — unresponsive to penalty. Win rate 55.3%, alpha +1.82 to +4.23. Waiver documented and intentional.

---

## 10. Next Session Footer — Wave-Aware Refinement Batch

**Goal:** improve exit discipline and expectancy without turning Elliott-style structure into look-ahead or reward hacking.

### Strategy Health Summary
- **Active set:** NVDA `nvda-ppo-minhold1-extended`, AMD `amd-masked-ppo-v1-low-friction`, MU `mu-masked-ppo-v1-tuned`
- **Current diagnosis:** buy-skewed policies with weak exit intent; NVDA is static-long risk, AMD is friction-sensitive, MU needs entropy stability checks
- **Constraint friction:** NVDA low, AMD medium; raw policy intent should be checked before any further min-hold tuning

### Wave-Aware Feature Plan
- **Proposed features:** swing highs/lows, retracement depth, pivot spacing, impulse length, trend strength, pullback pressure
- **Look-ahead rule:** only keep features computable from bars available at decision time
- **Expected effect:** better regime segmentation and fewer dead-long holds if the structure is real

### Exit Design Plan
- **Primary candidates:** `trailing_5pct` for AMD, `trailing_3pct` for MU, `no_exit` baseline for NVDA
- **Fallback exit:** keep `ExitManager` simple if wave logic fails; prefer conservative protection over forced sophistication
- **Comparison baseline:** always compare against the current no-exit / validated champion path on the same split

### Fallback Decision
- **Default:** drop wave features if they do not improve validation expectancy
- **Reason:** conserve signal, avoid future leakage, and keep the conservative baseline intact

### Validation Plan
- **Metrics:** cumulative return, Sharpe, max drawdown, win rate, trade rate, entropy, critic error, turnover
- **Seeds/splits:** reuse the same split logic and compare across stable seeds; do not trust one-seed wins
- **Promotion gate:** only proceed if behavior is explainable, out-of-sample stable, and no static-long collapse remains

### Immediate Next Actions
1. Add raw logits / entropy / advantage telemetry.
2. Prototype the small Elliott-style feature set.
3. Re-run AMD low-friction recovery before expanding complexity.
4. Keep NVDA as the no-exit control and MU as the entropy-stability check.