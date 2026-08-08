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

## Next steps
- [ ] Decide whether to re-promote AMD off the `min_hold_bars=1` fix — needs either a broader seed sweep to get more 6/6 champions, or accept seed 7 alone with the overtrade caveat.
- [ ] Tune `reward_turnover_penalty_scale` up slightly for AMD's 4 overtrading seeds and rerun to see if more reach 6/6.
- [ ] Root-cause MU seed 3's collapse the same way (phase1-telemetry rerun) — its `min_hold_bars=1` already matches the "fixed" value, so the mechanism is likely different from AMD's.
- [ ] Update `ensemble_config.json` and CLAUDE.md's promoted-tickers table once a decision is made — do not let this drift further out of sync (this is exactly how AMD ended up "re-promoted on a Sharpe number pulled from a run that made zero trades" per the 2026-07-06 addendum).
- [ ] Consider committing this session's new tooling (`src/data_integrity.py`, `src/sweep_drift.py`, `scripts/*`, tests) — nothing has been committed yet.

## Commands reference
- Refresh caches: `.venv/Scripts/python scripts/refresh_ticker_caches.py --tickers nvda,amd,mu`
- Integrity check: `.venv/Scripts/python scripts/check_data_integrity.py`
- Sweep drift comparison: `.venv/Scripts/python scripts/compare_sweep_drift.py --write-report`
- Collapse diagnostic: `.venv/Scripts/python scripts/diagnose_seed_collapse.py --leaderboard <csv> --ticker <T> --run-label <label> --seed <N>`
- AMD fix reproduction: see the exact one-liner in `PROJECT_STATE.md`'s 2026-08-08 addendum or this file's section 5.
