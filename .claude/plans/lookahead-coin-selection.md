# Fix look-ahead coin selection, then re-check carry v2/v3 on dev

## Context
`long_short_bucket_metrics` (`src/research/validation.py:213-215`) drops coins with a missing `fwd_return` **before ranking**. Whether tomorrow's return exists isn't knowable at trade time, so this is look-ahead. Every headline carry number uses it, as does the recovered `+2.144` script.

Goal: remove the look-ahead, and find out whether v2/v3 still clear their pre-registered dev gates (net SR > 1.5, max DD > -35%, DSR(6) > 0.95).

**Expected effect: possibly small.** Rows affected in the Binance dev panel (83,383 rows):

| Cause | Rows | Truth available? |
|---|---|---|
| Coin's data ends (LUNA, FTT, SRM, EOS, ...) | 11 | No |
| Gaps in the price archive (mostly 2022-02-25 and 2022-03-31, many coins at once) | 40 | Yes, price at next bar |
| ICP funding missing, 2021-05-11 to 2022-06-09 | 395 | Price yes, funding no |

## Part A: branch `fix/lookahead-coin-selection` from `origin/main`

**1. `src/research/validation.py`, `long_short_bucket_metrics`**
- Build `valid` from causal columns only: symbol, score, and vol/block/beta when used.
- Skip a date only if *every* target is NaN (trailing bars) or fewer than 2 coins are valid.
- A held coin with no forward return earns `0.0` (exit at last price); costs still apply. Treat +/-inf as missing, as today.
- **Second gap, found in review:** build the return map from *all* rows on the date, not just `valid` ones. Today a coin still held from an earlier tranche earns 0 once it loses its score, even when its return exists.
- Add `n_missing_fwd_held` and `missing_fwd_gross_weight` (over all nonzero held weights) to the returned metrics, including the early return for <2 periods.
- Leave `cross_sectional_rank_ic` alone: a correlation needs both values.
- Use PR #9's names (`weight_req_cols`, `target_series`) to make its later rebase easier.

**2. `src/research/runner.py`**: pass the two new counts into the leaderboard row.

**3. Tests in `tests/test_research_harness.py`**
- Setting a top-ranked coin's forward return to NaN doesn't change which coins are selected (fails on current code).
- The missing return books 0, is counted, and still pays turnover.
- A tranche-held coin that loses its score still books its real return.
- All-NaN trailing dates are skipped.
- With complete data, results are identical to before.

**4. New `scripts/check_missing_return_impact.py`** (dev only, no unlock option)
- Calls `evaluate_config` with `unlock_holdout=False` on the unchanged v2 and v3 configs, then rescores each returned panel as below.
- Writes one CSV to each experiment folder: `missing_return_check.csv`.
- **Never touches `leaderboard.csv` or `shards/`:** v2's leaderboard holds the one-shot holdout results.

| Case | Missing return treated as |
|---|---|
| Old | Rows missing *any* required column (or inf) removed first; must reproduce the committed leaderboard |
| Flat | 0 (new harness default); wrongly discards known ICP price moves |
| **Best known (deciding case)** | Real price move across gaps; price-only for ICP; 0 where data ends |
| Stress down / up | Best known, but -50% / +50% where data ends |

**5. Report**: short dated addendum in the v2 and v3 `REPORT.md`. Original numbers stay visible.

Commits: (1) fix + tests, (2) diagnostic + results. Then push, open a PR and run `pr-review-loop`. No merge without your go.

### Decision rule, fixed before running
Primary trials: `carry_taker_t3_vt15` (v2) and `b30_hedged_t3_vt15` (v3).
- **Best known fails any gate:** stop and report; no Part B or 4A.
- **Best known passes, but Flat or a stress case fails:** report as fragile; you decide.
- **All pass 3/3 gates:** carry stands; go to Part B.

No config changes or new variants. DSR stays at N=6 for the gate; I'll also print N=27 (all v1-v3 trials) for information only.

## Part B: after the Part A PR is merged
On `exp/hyperliquid-carry-v1` (PR #8), merge `main`, then port the recovered scripts as `experiments/hyperliquid_carry_v1/cross_venue_check.py`.
- Source: `oracle_check.py` and `diagnose_gate1.py` in `~\.gemini\antigravity\brain\4981a36f-e5dd-4fb7-b9cb-9f23efed3e52\scratch\`
- Reproduce `+2.144` as-is first, then use the fixed shared function in place of the script's private copy.
- Compare Binance and Hyperliquid signals on the **same coins and dates**; the original comparison did neither.
- Drop hard-coded user paths and the post-2025-11 section.
- Update PR #8's report: the pre-registered test failed, and the cross-venue result is post hoc.

## Not included
- Purging the last dev bar(s), whose forward return uses a holdout price (1 bar for v2/v3, 21 for EDGAR): separate fix.
- PR #9 rebase (it will conflict in `validation.py`), PR #10 wording, Phase 4.

## Verification
- New selection test fails before the fix and passes after.
- "Old" case matches the committed net SR: v2 `1.540983043330992`, v3 `1.697969861497183`. If not, stop and investigate before reading any other case.
- Use `.venv/Scripts/python` (system Python crashed reading the panel).
- `git diff` shows no change to either `leaderboard.csv`.
- Full `pytest tests/ -q`, with test files split across parallel processes; failures pasted verbatim.
- Any slow step is split by experiment (v2 and v3 in parallel).

On approval, copy this plan to `.claude/plans/lookahead-coin-selection.md`. The change is small and scoped, so I'll build it inline rather than use a subagent.
