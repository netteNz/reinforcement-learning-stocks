# Retroactive block-bootstrap check on promoted champions (2026-07-30)

Ported from the sibling crypto repo (`coinbase-rl-bot`)'s Branch G, where a moving block bootstrap
caught a rank-IC result that looked like a genuine near-miss on point estimates alone (positive
mean in both chronological halves) but turned out to be an artifact of overstated effective sample
size once corrected for serial correlation — all four cells failed once corrected. That correction
is generic to any statistic computed by averaging a serially correlated sequence and treating the
raw count as an independent sample size. This repo's 6-gate framework computes exactly that shape
of statistic (Gate 1: mean of a per-bar `is_correct` series; Gate 2: mean of a per-bar `trade_win`
series), and had never been checked for it. This is that check.

Script: `scripts/gate_bootstrap_check.py`. Raw output: `reports/gate_bootstrap_check_2026-07-30_raw.txt`.

## Finding 0 — CLAUDE.md's promotion table is stale, independent of everything below

CLAUDE.md's "Promoted Tickers" table lists only NVDA, AMD, MU, all "✅ Promoted." The canonical
source of truth (`staging/models/ensemble_config.json`, which CLAUDE.md itself calls "the single
source of truth for production ensembles") disagrees on two of the three:

| Ticker | CLAUDE.md table | `ensemble_config.json` (canonical) |
|---|---|---|
| NVDA | ✅ Promoted, seeds [3,13,7,42] | `production_ready: true`, seeds [3,13,7,42] — **agrees** |
| AMD | ✅ Promoted, seed [13] | `production_ready: false`, seed [21] — **UN-PROMOTED 2026-07-06**, policy collapsed to always-flat/cash (`test_trade_rate=0.0` confirmed directly against the leaderboard, matches the config's own note) |
| MU | ✅ Promoted | `production_ready: true` — agrees, but see Finding 2 below |
| AMZN | not listed | `production_ready: true`, seeds [7,13,42] — **promoted but absent from CLAUDE.md's table entirely** |
| GOOGL | not listed | `production_ready: true`, seed [13] — **promoted but absent from CLAUDE.md's table entirely** |
| AAPL | not listed | `production_ready: "monitor"` — borderline, correctly absent |

This is unrelated to the bootstrap question — it's a plain doc-vs-config staleness gap, the same
class of problem the crypto repo's CLAUDE.md had this session (see that repo's Non-Negotiable #1
correction). Fix independent of the rest of this report: update CLAUDE.md's table to match
`ensemble_config.json`, or explain why it doesn't.

## Method

For each ticker marked `production_ready: true`, loaded the exact production seeds (explicit
`seed_filter`/`run_label_filter` on `SparseEnsemble.load_top_n_models` — the existing
`simulate_ensemble_signals` in `src/signal_analytics.py` omits both and ranks by
`test_sharpe_ratio` across the *entire* leaderboard file, which risks silently picking unrelated
rows; this script does not have that gap), ran ensemble inference over the same chronological test
split `src/experiments.py` uses (70/15/15, test = last 15%), and enriched with the same truth
labels as production (`threshold=0.002`, `horizon_steps=1` — confirmed from the leaderboard, so no
overlapping-forward-return issue here, unlike the crypto repo's original `signal_probe.py` bug at
horizon > 1).

Block length is **not** a config value (`min_hold_bars` is 1 — non-binding — for both NVDA and MU).
It's the empirical mean run-length of consecutive identical `action` values in the actual test-period
signal: the real observed typical holding period, which is the actual mechanism inducing serial
correlation in `trade_win`/`is_correct` here (a held position's daily outcomes share one underlying
price move, they are not independent bets). 2000-resample 95% CI per ticker.

## Finding 1 — NVDA (the flagship, top-of-table champion) fails both gates once corrected

| Metric | Point estimate | Gate threshold | 95% block-bootstrap CI | Corrected verdict |
|---|---|---|---|---|
| Gate 1 actionable accuracy | 0.5595 (n=336) | ≥ 0.525 | [0.5089, 0.6042] | **fails** — CI low 0.5089 < 0.525 |
| Gate 2 trade win rate | 0.5399 (n=363) | ≥ 0.50 | [0.4931, 0.5868] | **fails** — CI low 0.4931 < 0.50 |

Both gates' CI lower bounds sit below their respective thresholds once corrected.

Empirical block length: **5 bars** — NVDA's ensemble holds a position for ~5 consecutive trading
days on average before flipping. Treating 336-363 per-bar outcomes as independent samples (as the
point-estimate gate check implicitly does) overstates the effective sample by roughly that same
factor. Once corrected, the 3.4-6.4 percentage-point margin the point estimates had over their
thresholds is not distinguishable from noise.

## Finding 2 — MU clears Gate 2 but fails Gate 1, and its effective sample size is a separate red flag

| Metric | Point estimate | Gate threshold | 95% block-bootstrap CI | Corrected verdict |
|---|---|---|---|---|
| Gate 1 actionable accuracy | 0.5509 (n=403) | ≥ 0.525 | [0.5161, 0.6030] | **fails** (CI low 0.5161 < 0.525) |
| Gate 2 trade win rate | 0.5469 (n=426) | ≥ 0.50 | [0.5117, 0.5986] | **clears** |

Empirical block length: **86 bars**, against a 429-bar test period. That means MU's ensemble
effectively made on the order of **five independent position decisions** during the entire test
window, not the 400+ the leaderboard's `test_actionable_support` column implies. The
`ensemble_config.json` note claiming "100% trade rate, 54.9% accuracy, +3.07 alpha per seed" as
evidence of "policy is learning directional signal" is consistent with one or two sustained,
lucky/unlucky holds dominating the entire result, not a repeatable pattern of accurate calls. Gate
2 clearing the corrected CI here is a much weaker signal than it looks, given how few independent
observations actually back it.

## Finding 3 — AMZN and GOOGL could not be checked; their config itself looks broken

Both are marked `production_ready: true` in `ensemble_config.json`, pointing at
`leaderboard_csv: "data/experiment_leaderboard.csv"`. That file contains **zero** rows for either
ticker (confirmed directly — `data/experiment_leaderboard.csv` contains only NVDA rows, 8 total,
none matching `sweep_amzn_stage1_v2` or `googl_ppo_pilot`). This means the promoted-champion claim
for these two tickers is currently **unverifiable from the files the config itself points to** —
independent of the bootstrap question, this looks like either a leaderboard file that was reset/
overwritten after promotion, or a config pointing at the wrong file. Flagging rather than guessing
which; not fixed here.

## Bottom line

Of the three tickers this session could actually check:

- **AMD**: correctly not promoted (config already reflects the policy collapse; CLAUDE.md's table
  is just stale).
- **NVDA**: promoted and CLAUDE.md's flagship example — **fails both gates once corrected for the
  serial correlation its own ~5-day holding period induces.**
- **MU**: promoted — **fails Gate 1 once corrected, and Gate 2's pass is backed by an effective
  sample of roughly five independent decisions, not the 400+ implied by the raw metric.**

Two AMZN/GOOGL: unverifiable as configured, separate issue, flagged not resolved.

**This does not mean these models are unprofitable or should be pulled** — that's a decision this
report doesn't make. It means the specific statistical claim the 6-gate framework makes to justify
promotion (accuracy/win-rate cleared a bar with N≈300-400 independent observations) is not actually
supported once the observations' real independence is accounted for. The framework's gates were
designed and thresholded assuming per-bar independence; they've never held every promoted champion
to a test that doesn't assume it, until now. Whether to re-derive the gate thresholds for a
corrected-CI world, re-run promotion for NVDA/MU under the corrected bar, or treat this as
diagnostic-only pending a wider review is a decision for the user, not something resolved here —
this report's job is to make sure that decision is made with the corrected numbers in view, not the
original point estimates.
