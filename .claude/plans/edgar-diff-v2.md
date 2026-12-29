# Phase 4B: `edgar_diff_v2` (lexical breadth test) + sweep progress bars

Status: approved 2026-12-28. Branch `feature/edgar-diff-v2`. CPU only, dev data only.

## Question
Does the *Lazy Prices* lexical signal (filings that change a lot from the prior comparable filing
underperform) survive on ~150 small/mid caps, once the pilot's measurement flaws are fixed?

The v1 pilot (25 stocks) had IC +0.0405 but net Sharpe -0.019. Checks on its dev filings (no returns used):

| Pilot flaw | Evidence |
|---|---|
| Text cut at 40,000 chars | On average only 10.7% of 10-K text and 27.4% of 10-Q text was scored; ~100% truncated |
| 10-Qs compared with the previous quarter | Median TF-IDF distance 0.165 for Q1-vs-prior-Q3, 0.055 for the other 10-Q pairs: a calendar effect, not news |
| 95-day staleness cap | 27.8% of same-company filing gaps are longer, so signals drop out; only 2.8% exceed 130 days |
| Same-session trading | 7.3% of filings are accepted 15:00-16:00 ET, too late to score and trade at that close |
| Failed downloads swallowed | A missing filing silently pairs its neighbours |

## Fixed decisions
- **Universe:** 150 US companies, seeded random draw, committed before any return is looked at.
- **Trials (3, taking the EDGAR total to 9):**

| Trial | Text | Compared with | Score | Role |
|---|---|---|---|---|
| `v1_breadth` | first 40,000 chars | previous same-form filing | raw, as v1 `lexical_only` | does breadth alone help? |
| `fulltext_yoy` | full | same form, same period a year earlier | percentile vs trailing-12-month same-form filings | **primary** |
| `fulltext_yoy_sector` | full | as above | as above, ranked within sector | sector-neutral check |

- All three: 130-day staleness, trade one session after the v1 `t_eff`, `rebalance_step=21`, `purge_bars=22`,
  `embargo_bars=21`, `n_splits=5`, `top_frac=0.2`, `inverse_vol_col="raw_vol_20d"`, `holdout_start="2025-11-01"`.
- **Costs:** 12 bp per side (`fee_bps=2`, `spread_bps=10`). Stress at 7 and 22 bp.
- **Information only, never used to select:** cost stress, same-session trading, all 21 rebalance phases.
- **Holdout:** never download a price or filing dated after 2025-10-31. Never pass `unlock_holdout=True`.
- **Decision rule (applied to `fulltext_yoy` only, at 12 bp):**
  1. net Sharpe > 1.5 and max DD better than -35% and DSR(9) > 0.95 -> ask the user about a one-time holdout test.
  2. else mean IC >= 0.02 with t >= 2 and net Sharpe >= 0.5 -> 4C is worth planning.
  3. else -> close the EDGAR track and skip 4C.
  - IC t-stat = Newey-West with 21 lags on the daily OOS IC series (21-day labels overlap).
  - A pass is provisional because of survivorship (below).

## Components

### 1. `src/research/progress.py` (new, shared) + `src/research/runner.py`
`sweep_progress(description, total, *, console=None, min_interval_s=15.0)`: context manager yielding a tracker with
`.advance(n=1)` and `.update(status=...)`.
- Terminal: Rich bar with description, bar, M/N, percent, elapsed, ETA, status text.
- Not a terminal: plain flushed lines `[desc] 12/150 (8%) elapsed 1m02s ETA 11m53s | status`, throttled to
  `min_interval_s`, always printing the first and last. This is what a log file shows.
- ETA = elapsed / completed * remaining, so it appears after the first item. Show `--` before that. Cached/skipped
  items must not distort it: allow `advance(n, counted=False)` for work that was already done.
- An exception inside the block must propagate and leave the terminal usable. Must not crash on a cp1252 console.
- `run_worker`: wrap the config loop; status = trial name. **No numeric change:** a test compares the shard CSV with
  one built by calling `evaluate_config` directly.
- `experiments/edgar_diff_v1/fetch_data.py`: add `TimeRemainingColumn` to the existing bar. Nothing else in v1 changes.

### 2. `experiments/edgar_diff_v2/universe.py` -> `universe.csv` (committed)
1. SEC frames `us-gaap`/`dei` `EntityPublicFloat`, `USD`, `CY2018Q2I`. Keep `loc` starting `US-` and float
   $0.5-10B.
2. Map CIK to the current ticker with `company_tickers.json` (first listed ticker). Drop the v1 `UNIVERSE_25`.
3. Shuffle once with a fixed seed (`20261228`) after sorting by CIK. Walk the list and keep a company if:
   - its submissions JSON shows the frames accession is a 10-K filed on or before 2019-06-30 (point in time);
   - it is listed on NYSE/Nasdaq, and SIC is not 6770 (blank-check) or 6221 (commodity pools: the
     first draw picked the ETFs DBA and DBC; changed before any return was computed);
   - median daily dollar volume for 2019-01-02..2019-06-28 is >= $5M with >= 100 sessions
     (`auto_adjust=False` close x volume, so later splits don't matter);
   - its sector has < 25% of the 150 slots.
4. Stop at 150. **Never** screen on anything after 2019-06-30: no survival, filing-count or return filter.
5. Sector from SIC (documented mapping in code, ~10 groups). `universe.csv`: symbol, cik, name, sic, sector, float,
   median dollar volume, draw order. Also write the funnel (count after each filter) for the report.

Known limits to document: companies acquired, delisted or renamed since 2019 have no current ticker (34% of the
eligible pool), so there is survivorship bias; June-30 float selects mostly December year-ends.

### 3. `experiments/edgar_diff_v2/fetch_data.py`
- Import v1 helpers (`load_sec_user_agent`, `RateLimiter`, `_get_with_backoff`, `fetch_raw_filing_html`,
  `clean_filing_html`, `map_acceptance_to_effective_date`, `fetch_prices`, `build_same_form_pairs`). v1's parser drops
  `reportDate`, so v2 has its own columnar parser that keeps it (paginated archive files included).
- Filings 10-K/10-Q filed 2018-01-01..2025-10-31. Prices 2019-01-02..2025-10-31; the panel starts 2019-07-01.
- Download with a small thread pool (4) sharing **one** `RateLimiter`. Clean in a process pool (max 6, `spawn`-safe).
  Two progress bars. Cache raw HTML and the full cleaned text (needed for 4C); atomic writes; reruns resume.
- **Fail closed:** collect every failed download and every filing whose cleaned text is < 5,000 chars, print them
  all, write `failures.json`, exit non-zero, and do not score. The only way past is a committed
  `excluded_filings.csv` (accession, reason); excluded filings count in the report and are never bridged:
  a filing whose comparison filing is excluded gets no score.
- Never print or log the User-Agent value. Never write it to a file.

### 4. `experiments/edgar_diff_v2/scorers.py`
- `v1_breadth`: v1 pairs and v1 `score_lexical` on text cut to `MAX_FULL_TEXT_CHARS`. Same numbers as v1 for the same
  input (tested).
- `fulltext_yoy`: match the same form whose `reportDate` is nearest to one year earlier, within 350-380 days. No match
  -> no score (count it). Score uncut text with the same `score_lexical`.
- Trailing percentile, separately for `lex_tfidf_dist` and `lex_risk_word_delta`: rank among same-form filings from the
  whole universe with `t_eff` in [own - 365d, own) (strictly earlier), needing >= 30 peers, else NaN.
- Process pool + progress bar. Never treat missing text as zero change: raise.

### 5. `experiments/edgar_diff_v2/spec.py`
- Shift `t_eff` one NYSE session later **before** panel assembly.
- `assemble_daily_panel` only knows v1 score names: call it once per score family with `max_stale_days=130` and rename
  its outputs, then merge `sector` back on.
- Composite as v1 `lexical_only`: mean of the negated cross-sectional ranks of the two components. Eligibility is
  per trial. `fulltext_yoy_sector` ranks within sector per date (sectors with < 5 eligible names pooled as `Other`).
- `--smoke` synthetic panel so `scripts/run_experiment.py --exp edgar_diff_v2 --smoke` works.

### 6. `experiments/edgar_diff_v2/run_sweep.py`
`--stage universe|fetch|score|sweep|all`, `--artifacts-dir`, `--tickers` (test runs only; refuses to write
`universe.csv`, `leaderboard.csv` or any committed file).
- `sweep` on the real universe refuses to run unless `HYPOTHESIS.md` and `universe.csv` are committed and unmodified.
- Remove this experiment's old `shards/worker_*.csv` first (merge would count stale ones), then
  `run_worker` -> `merge_shards` -> add `dsr_9 = deflated_sharpe_ratio(..., n_trials=9)`. `merge_shards`' own DSR uses
  3 trials and must not be reported.
- `robustness.csv`: cost stress, same-session trading, 21 phases, IC t-stat, yearly IC and return, sector exposure.
- Ends with a Rich results table, the decision-rule outcome, and GPU memory before/after (`nvidia-smi`, optional).

### 7. `experiments/edgar_diff_v2/HYPOTHESIS.md`
Pre-registration: everything in "Fixed decisions", the flaw table, known limits (survivorship; short borrow cost is not
modelled), and what is information only.

## Order of work
1. Subagent (Sonnet) builds sections 1-7 and `tests/test_edgar_diff_v2.py`, `tests/test_research_progress.py`.
   It may run a 3-stock end-to-end with **v1 pilot** tickers in a scratch artifacts dir. It must not draw the real
   universe, download it, or compute any return on it. It doesn't commit.
2. Main session reviews the diff, runs the full suite and the end-to-end.
3. Draw the universe; commit code, `HYPOTHESIS.md` and `universe.csv`; push.
4. Full download, then score, then sweep (once).
5. `REPORT.md` with tables; PR; `pr-review-loop`. No merge without the user's go.

## Tests that matter
- Year-ago match: 52/53-week years, missing year, excluded comparison filing gives no score.
- Percentile is causal: changing or adding later filings never changes an earlier score; < 30 peers gives NaN.
- One-session delay: a filing accepted 15:30 ET Monday first affects Tuesday; after 16:00 Friday, Tuesday.
- `v1_breadth` reproduces v1 scores; a change past char 40,000 moves `fulltext_yoy` but not `v1_breadth`.
- Failed or near-empty filing stops the run with a non-zero exit.
- Nothing after 2025-10-31 is requested (assert on the request bounds) or present in the panel.
- Universe draw is deterministic, uses no post-2019-06-30 data, respects the sector cap.
- Sector-neutral ranks: a uniform shift to one sector's scores changes nothing.
- DSR uses 9. Decision rule hits each of the three outcomes at its boundaries.
- Progress: terminal and plain modes, ETA maths, exception propagation, cp1252, unchanged `run_worker` output.
