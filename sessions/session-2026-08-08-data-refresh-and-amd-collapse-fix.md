# Session Handoff — 2026-08-08

## Context

Started from a simple question ("can I add duckdb to traverse the parquets?") and ended up: building a real DuckDB-based data-integrity auditor, discovering all promoted-ticker caches were 94-130 days stale, refreshing them, building sweep-drift comparison tooling, and using it to catch that AMD's `production_ready: false` policy collapse is fully reproducible — then root-causing and fixing it via Phase 1 telemetry (actor logits/entropy), confirming the exact mechanism already documented for NVDA's earlier collapse applies to AMD too.

## What was completed

### 1) DuckDB data-integrity checker
- `src/data_integrity.py` + `scripts/check_data_integrity.py`: per-file checks (null/duplicate/out-of-order Date, min rows, NaN/Inf, High<Low invariant, RawClose positivity, staleness vs. today, trading-day gaps, frozen-price runs, extreme single-bar moves) plus `check_cross_file_consistency()` (joins each ticker's raw/stationary parquet on Date, verifies RawClose agrees).
- Real finding: all 30 cache files were 94-130 days stale. AMD's known 2016-04-22 52.3% single-day move verified as a real historical event, not corruption.
- `duckdb` added to `requirements.txt`.

### 2) Cache refresh
- `scripts/refresh_ticker_caches.py`: force-refreshes whichever cache variant(s) (raw/`_stationary`) already exist per ticker via `get_tech_training_data(refresh=True, news_refresh=False)`. `get_tech_training_data()` has no daily staleness check — `refresh=True` does a full re-download from 2015-01-01, not incremental.
- Refreshed NVDA/AMD/MU (5 files); all now end 2026-08-07/08, verified clean by the integrity checker.

### 3) Sweep-drift comparison tooling
- `src/sweep_drift.py` + `scripts/compare_sweep_drift.py`: compares a new sweep against the production baseline per ticker (seeds/run_label read from `ensemble_config.json`). Baseline selection filters out collapsed rows (`test_actionable_accuracy==0 and test_trade_rate==0`) before picking the most recent row per seed — `experiment_leaderboard_history.csv` is an append-only log with conflicting rows per seed (confirmed real: MU's most recent seed-3/42 rows are collapsed even though the ticker is currently promoted on earlier good rows).

### 4) Ran the actual sweep, found real drift
- Reproduced NVDA/AMD/MU production configs exactly (seeds, timesteps, full reward-shaping config pulled from the matching leaderboard rows) against refreshed data.
- **Mistake made and fixed**: first AMD one-liner omitted `--use-action-masking` since `ensemble_config.json`'s `amd` entry doesn't list that key — but the run label (`amd-masked-ppo-v1-low-friction`) and `diagnose_amd.py` (loads `MaskablePPO`) both indicate masking was actually used originally. First "AMD collapse is fixed" result was a false positive from this config mismatch.
- **Also caught and fixed**: didn't redirect `--reward-leaderboard-path`/`--summary-path` on the first sweep, so those defaulted to production paths and got overwritten. Restored via `git checkout --` (nothing lost — same data exists in `data/experiment_snapshots/*_refresh-0807.csv`). Second sweep isolated all three output paths.
- NVDA: healthy, all 4 seeds 6/6 gates, drifting toward more active trading (trade rate up, one seed 4%→76%).
- AMD (corrected, masked, 5 seeds): **100% collapse reproduced identically across all 5 seeds** — 0 Sharpe, 0 accuracy, 0 trade rate, every seed.
- MU: seeds 7/42 healthy; seed 3 newly collapsed (was healthy in the production baseline).

### 5) Built a reusable collapse diagnostic, root-caused AMD
- `scripts/diagnose_seed_collapse.py`: generalizes `scripts/diagnose_amd.py` — reads exact env config + `model_path` straight from a leaderboard row (ticker/run_label/seed) instead of hardcoding config or glob-guessing the model file. Loads `MaskablePPO` or falls back to `PPO`.
- Confirmed MU seed 3 and AMD (masked) both show the identical signature: action 0 (Hold) on 100% of steps, both val and test splits.
- `PROJECT_STATE.md`'s existing 2026-07-06 ADDENDUM had already ruled out a masking *code* bug (confirmed via direct reproduction) and identified the real mechanism: policy converges to a persistent near-50/50 action split, which resolves to "always cash" under deterministic argmax. It also documented NVDA's *identical* earlier collapse, fixed by `min_hold_bars: 3→1` — a fix AMD's config never received.
- Reran AMD with `--min-hold-bars 1` (was 3) and `--phase1-telemetry`, plus `--n-envs 4` (halved from default 8, doubling policy updates from ~4 to ~8 within the same `--timesteps 60000` budget — SB3 does one policy update per `n_steps(2048) × n_envs` env-steps collected).
- **Telemetry directly confirms the mechanism**: seed 7's `entropy.csv` shows `entropy≈0.693` (=ln 2, literal coin flip) and `action_prob≈0.50` early in training, sharpening by the end to `action_prob≈0.67-0.80` toward action 1 (Long) — the same coin-flip that resolved to cash under `min_hold_bars=3` resolves to trading under `min_hold_bars=1`.
- **Result: all 5 seeds recovered from total collapse.** Seed 7 passes 6/6 gates (Sharpe 1.70, alpha +2.33, accuracy 54.5%, win rate 54.1%, trade rate 70.3%). Seeds 3/13/21/42 also recovered (Sharpe 1.39-1.42, alpha +1.71-1.83) but overtrade (Gate 6 fails at 98-100% trade rate) — a smaller, separate reward-tuning problem.

### 6) Other
- CLAUDE.md: added a "Subagent Dispatch Preferences" section (Haiku for simple Explore lookups only — a same-prompt Haiku-vs-default comparison this session showed Haiku fabricating Sharpe-ratio values while reading `experiment_leaderboard_history.csv`, confirmed wrong against the real file).
- Status line (`~/.claude/statusline-command.sh`, outside this repo): added a usage-limit segment (5h/7d `used_percentage`, color-coded), verified working.

## Files changed
- `requirements.txt` — added `duckdb`
- `src/data_integrity.py`, `scripts/check_data_integrity.py`, `tests/test_data_integrity.py` — new
- `scripts/refresh_ticker_caches.py`, `tests/test_refresh_ticker_caches.py` — new
- `src/sweep_drift.py`, `scripts/compare_sweep_drift.py`, `tests/test_sweep_drift.py` — new
- `scripts/diagnose_seed_collapse.py`, `tests/test_diagnose_seed_collapse.py` — new
- `data/tech_training_data_{nvda,nvda_stationary,amd,amd_stationary,mu_stationary}.parquet` — refreshed
- `CLAUDE.md`, `PROJECT_STATE.md` — updated
- `reports/data_integrity_check_2026-08-07.md`, `reports/sweep_drift_comparison_2026-08-07.md` — new reports
- `data/experiment_leaderboard_refresh_audit.csv` + isolated reward-leaderboard/summary files — scratch sweep-comparison data (not production)
- `data/audit/phase1_runs/amd-low-friction-minhold1-8updates-0808/seed*/` — new telemetry (entropy.csv, advantages.csv per seed)

## Validation performed
- `.venv/Scripts/python -m pytest tests/ -v` — 65 passed, 1 skipped, no regressions (run after cache refresh; re-verify after this session's newest additions before committing).
- `scripts/check_data_integrity.py` — all 5 refreshed files clean (structural + cross-file checks).
- `scripts/evaluate_sweep.py` — run against every sweep label discussed above for gate pass/fail (not `--promote`, no config changes applied).
- Manually restored `data/experiment_reward_leaderboard.csv`, `data/experiment_reward_leaderboard_history.csv`, `data/experiment_summary.json` via `git checkout --` after confirming the accidental overwrite; confirmed clean diff after.

## Current state
- **Working**: NVDA production config is healthy on refreshed data. AMD's collapse is understood and a working fix (`min_hold_bars=1`) is validated across 5 seeds with a genuine 6/6-gate champion (seed 7).
- **Partially done**: AMD's 4 non-champion seeds need reward tuning (turnover penalty) to fix overtrading before a real ensemble is viable. MU seed 3's collapse is observed and characterized but not yet root-caused (unlike AMD, no known architectural fix identified).
- **Known issues/risks**: `ensemble_config.json` and CLAUDE.md's promoted-tickers table are intentionally untouched — they do not yet reflect any of this session's findings. Anyone reading CLAUDE.md's "Promoted Tickers" table without reading this file or `PROJECT_STATE.md`'s addenda will see stale status (AMD listed "✅ Promoted" there despite `production_ready: false` in the actual config).

## Next steps (superseded — see "Continued" section below for the live list)

---

## Continued (same day, post-commit `7b8b2fe`) — PAUSED HERE, resume tomorrow

Everything above this line is committed. Everything below is **uncommitted** as of pausing.

### 7) Disproved "not enough policy updates" as AMD's root cause
- User asked to test whether more policy updates (not just the 8 from the committed fix) would let the policy learn genuine state-dependent behavior instead of "buy once, hold forever." Ran AMD at `--timesteps 400000 --n-envs 8` (~24 updates vs ~8), 5 seeds, `--phase1-telemetry`, watched live via a `Monitor` task polling `entropy.csv` for the same collapse signature (entropy→near-0, `action_prob`→>0.95 sustained).
- Seeds 3 and 7 both reproduced the **identical** single-entry-then-hold-forever pattern (confirmed via direct policy replay, not just telemetry) despite 6.67x more training. **Stopped the run early** (killed both the training task and the Monitor) once 2/5 seeds confirmed the pattern, to avoid burning compute on seeds 13/21/42 — same result was near-certain.
- Conclusion: not a training-budget problem.

### 8) Found the real root cause: AMD's entire history is one dominant trend, not a reward bug
- User asked whether exit signals (`ExitManager`) are part of "the whole thing" — good catch. Confirmed `_simulate_with_model` (the function behind every leaderboard/gate metric used all session) runs the raw model through `TradingEnv` with **no `ExitManager` involved at all**; `ExitManager` only appears in `src/ensemble.py`, `src/trading_agent.py`, `scripts/backtest_exit_rules.py` — a separate downstream pathway.
- Checked `data/audit/exit_backtest/backtest_summary.md`'s hardcoded `BASELINES` dict: pre-collapse AMD (captured 2026-05-18, before whatever caused the later collapse) had `avg_hold_bars=3.6` with **no exit rule applied** — proof a healthy AMD model does cycle in/out on its own; `ExitManager` is a refinement layered on top, not a crutch for a model that never exits at all. So "buy once, hold 400+ bars" is genuinely abnormal, not excused by the two-layer architecture.
- My first theory (reward_turnover_penalty=0 removes all cost to holding) doesn't hold up mechanically — that penalty fires on *any* position change, entry or exit, so raising it would penalize selling too.
- **Real cause, confirmed with data**: AMD's buy-and-hold return is **+3016% (train, 2015-2023), +74% (val), +233% (test)** — every split, not just one window. A Sharpe-maximizing policy correctly converges to "stay long" because that's genuinely close to optimal across the *entire* available history; there's no regime in the data where exiting would have paid off in aggregate, despite real drawdowns (-65%/-39%/-48%) along the way. This is the same pattern already documented for MU ("Gate 6 Waiver... documented bull cycle") — AMD just hadn't been recognized as one yet.

### 9) Found the repo's own prescriptive playbook for this exact situation
- `.github/skills/wave-aware-refinement-fallback/SKILL.md` — not one of my invokable Claude Code skills (authored for a different agent framework, `.github/` convention), but verified accurate against real code (correctly references `min_hold_bars`, `ExitManager`, ticker set, Binary PPO/masking). Its diagnosis section describes AMD's exact situation. Prescription: stop trying to make PPO learn exits; separate entry (PPO) from exit (`ExitManager`), matching how NVDA/MU already run.
- A sibling file, `.github/skills/quant-refinement-engineer/SKILL.md`, was checked and found **inaccurate** against this codebase (wrong config path `configs/ensemble_config.json` vs real `staging/models/ensemble_config.json`; wrong entry point `src/train.py` vs real `src/experiments.py`; example `action_masks()` snippet doesn't match the real masking logic) — flagged to the user, not trusted.

### 10) Built a single-model override for `scripts/backtest_exit_rules.py`, found and fixed a real bug
- **Blocker**: the script only loads models via `ensemble_config.json`'s `active_seeds` (AMD: `[21]`, the old broken seed) — no way to backtest our new seed-7 champion without editing that config, which is off-limits without a promotion decision.
- Added `--model-seed`/`--model-run-label` CLI flags, a `_SingleModelEnsemble` adapter class, and `_load_single_model_ensemble()` (reuses `diagnose_seed_collapse.load_row`/`load_model` rather than duplicating). Output written to new filenames (`amd_seed7_amd-low-friction-minhold1-8updates-0808_{val_results,test_result}.csv`, `backtest_summary_amd_seed7_*.md`) so the existing pre-collapse baseline files aren't touched.
- **First attempt silently produced zero trades on every config, including `no_exit`.** Root cause (two-fold): (1) a hand-rolled logit/softmax extraction bypassed SB3's own obs-shape validation, masking a real shape mismatch (27 vs 28 dims); (2) more importantly, `_run_one_config`'s hardcoded env never sets `use_cooldown_obs=True`, so `TradingEnv._get_obs()` fed **raw, unnormalized** `[balance≈10000, shares_held]` into the observation instead of the normalized ratios the model actually trained on — wildly out-of-distribution input that saturates the policy into a fixed output regardless of market state.
- Fixed by (a) switching to `model.predict(obs, deterministic=True)`, mirroring `src/ensemble.py`'s already-proven `SparseEnsemble.ensemble_predict`, and (b) threading an `obs_kwargs` override through `_run_one_config` that applies the leaderboard row's real `use_cooldown_obs`/`binary_actions`/`min_hold_bars` — while deliberately leaving friction params (`spread_bps`, `slippage_bps`, `transaction_cost_rate`, `trade_penalty`) at the tool's own realistic values (that split is the tool's actual purpose, not a bug).

### 11) Real exit-rule result for AMD seed 7 — promising
Ran: `.venv/Scripts/python scripts/backtest_exit_rules.py --ticker amd --leaderboard data/experiment_leaderboard_refresh_audit.csv --model-run-label amd-low-friction-minhold1-8updates-0808 --model-seed 7`

Val sweep selected `trailing_10pct` (Sharpe 1.152, 10 trades, 30.4 avg hold). Test result:

| Metric | no_exit baseline (2026-05-18) | seed-7 + `trailing_10pct` |
|---|---|---|
| Sharpe | 0.986 | **1.559** |
| Max drawdown | -0.555 | -0.287 (better) |
| Win rate | 0.488 | 0.600 |
| Avg hold | 3.6 bars | 49.8 bars |
| Trades | — | 5 |

3/4 success criteria PASS (Sharpe, MaxDD, win_rate); only `exit_rate in [0.02,0.15]` fails narrowly (actual 0.160). This is a genuinely strong result — beats the pre-collapse historical baseline on Sharpe and drawdown. **Not yet interpreted with the user** (session paused right after this output).

## Current state (updated)
- Committed (`7b8b2fe`): everything through section 6 above.
- **Uncommitted**: `scripts/backtest_exit_rules.py` (single-model override + obs_kwargs fix), new files under `data/audit/exit_backtest/` (seed-7 backtest results) and `data/audit/phase1_runs/amd-low-friction-minhold1-400k-8envs-0808/` (partial telemetry from the stopped 400k run — only seeds 3 and 7 have data), one orphaned model checkpoint (`model_20260808-051235Z_..._400k-8envs-0808_seed3.zip`).
- `tests/test_backtest_exit_rules.py` was planned (per the approved plan's Verification section) but **not yet written** — next session should add it before considering this done.
- `bash.exe.stackdump` (stray MSYS2 crash log, unrelated) and `.claude/settings.local.json`/`package-lock.json` (unrelated local/tooling diffs) are present but not part of this work — exclude from any future commit, same as last time.

## Next steps (live list, resume here)
- [ ] **Interpret the seed-7 + trailing_10pct result with the user** — decide if this is good enough to consider for promotion, or if Part C's Hypothesis 2 (`reward_drawdown_penalty_scale` increase) is still worth testing on top.
- [ ] Write `tests/test_backtest_exit_rules.py` for the `_SingleModelEnsemble` adapter / CLI override / `obs_kwargs` threading (planned, not done).
- [ ] Run the full test suite (`pytest tests/ -v`) before committing this batch — not yet re-verified since the `backtest_exit_rules.py` changes.
- [ ] Consider running the same single-model exit-rule backtest against AMD's other 4 recovered seeds (3/13/21/42) for comparison — they overtrade raw but might also respond well to exit rules.
- [ ] Root-cause MU seed 3's collapse (phase1-telemetry rerun) — still unresolved, its `min_hold_bars=1` already matches AMD's fix so the mechanism is likely different.
- [ ] Once a promotion decision is made for AMD (and MU seed 3 is resolved), update `ensemble_config.json` and CLAUDE.md's promoted-tickers table — don't let this drift out of sync again.
- [ ] Commit this batch (`backtest_exit_rules.py` + new audit/telemetry files) once tests are written and passing.
- [ ] Clean up the orphaned 400k-run artifacts (partial telemetry, one stray model checkpoint) — decide whether to keep as evidence or delete; they document the disproven "more updates" hypothesis so probably worth keeping, but flag for the user.

## Commands reference
- Refresh caches: `.venv/Scripts/python scripts/refresh_ticker_caches.py --tickers nvda,amd,mu`
- Integrity check: `.venv/Scripts/python scripts/check_data_integrity.py`
- Sweep drift comparison: `.venv/Scripts/python scripts/compare_sweep_drift.py --write-report`
- Collapse diagnostic: `.venv/Scripts/python scripts/diagnose_seed_collapse.py --leaderboard <csv> --ticker <T> --run-label <label> --seed <N>`
- AMD fix reproduction: see the exact one-liner in `PROJECT_STATE.md`'s 2026-08-08 addendum or this file's section 5.
- Single-model exit-rule backtest: `.venv/Scripts/python scripts/backtest_exit_rules.py --ticker amd --leaderboard data/experiment_leaderboard_refresh_audit.csv --model-run-label amd-low-friction-minhold1-8updates-0808 --model-seed 7`
- Plan file for this whole arc: `C:\Users\Emanuel\.claude\plans\we-should-implement-it-cuddly-truffle.md` (Part C / next-hypothesis section still relevant tomorrow).
