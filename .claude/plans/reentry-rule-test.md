# Plan: buy-back rule test for the 200-day trend rule

## Context

The fund backtests (2026-12-10, `data/audit/fund_backtests/summary.md`) found that a month-end 200-day trend rule on US stocks cut the worst loss from 55.6% to 23.5% but cost about 1 point a year after tax, and trailed holding by 4 points a year since 2010. Most of that cost is late re-entry: after a fast rebound the rule waits in T-bills until the price is back above the 200-day average.

The user wants to build on this by changing **when to buy back, based on how the market is recovering**. Agreed in chat on 2026-12-11:

1. Test a fixed buy-back rule first, on unseen data. If it fails, park it.
2. If it passes ("holds up"), go into more detail on it.
3. Only after a fail: design a new recovery-buying approach and mix both, in a later plan, tested on data kept unopened here.

Outcome: `data/audit/reentry/summary.md` with a pass/park verdict, and if it passes a detail section and a recommendation.

## Data

| Period | Source | Role |
|---|---|---|
| 1993-03 to 2026-11 | Spliced VTSMX/VTI in `data/funds/` (already used) | Choose the rule |
| 1926-07 to 1993-02 | Ken French daily factors: market total return and T-bill rate | **Unseen test, used once** |
| Foreign indexes (Japan, Canada, UK, Germany) | Yahoo | **Not downloaded or opened.** Reserved for the later "new design and mix" step |

The French series matches the spliced VTI series over their shared years (monthly correlation 0.9987). It includes dividends and a T-bill rate, but no dividend/price split.

## Rules, fixed before any run

Selling is the same in every version: at each month's last trading day, if the total-return index is below its 200-day average, sell at the next day's close. Buy-back is checked daily while out and fills at the next day's close.

| Rule | Buy back when |
|---|---|
| `plain` (benchmark) | a month-end close is above the 200-day average (today's rule) |
| `daily200` | any daily close is above the 200-day average |
| `ma50` | close is above its 50-day average |
| `bounce10` | close is at least 10% above the lowest close since the sale |
| `halfway` | close has regained at least half the fall from the highest close in the 252 days before the sale to the lowest close since the sale |

Early buy-backs (`ma50`, `bounce10`, `halfway` while the price is still under the 200-day average) are **on probation**:

- The month-end sell check is paused.
- A close below the lowest close since the original sale sells at the next day's close, and the rule is out again with the same low still tracked.
- Probation ends at the first month-end check where the close is above the 200-day average; the normal sell rule then applies.

`daily200` has no probation: after it buys, the normal month-end sell check applies from the next month end.

No parameter of these rules is tuned. Costs (2 bp per switch) and the tax model are unchanged from `simulate_taxable`.

## Procedure and pass rule

1. **Selection (seen data, after tax at 24%/15%).** Run all five on 1993-03-01 to 2026-11-30. The candidate is the non-plain rule with the highest after-tax yearly return (after the final sale) among those whose max drawdown is at least 25% smaller than holding's.
2. **Park without opening the unseen data** if no candidate has a higher after-tax return than `plain` on the seen data.
3. **Unseen test, once, candidate only**, against `plain` and holding on 1926-07 to 1993-02. Tax model with all return treated as price gain and today's 24%/15% rates (this slightly favours holding, so it works against the candidate).
4. **Pass needs all three:**
   - after-tax yearly return at least 0.3 points above `plain`;
   - max drawdown no more than 5 points deeper than `plain`'s;
   - max drawdown at least 25% smaller than holding's.
5. Fail: write the verdict, park the rule, stop. The detail stage does not run.

The runner enforces the order: the unseen run needs an explicit `--open-holdout` flag, refuses to run unless the selection file exists and names a candidate, and records the date it was opened in `data/audit/reentry/holdout_opened.json`. A second `--open-holdout` run is refused unless the stored candidate is the same.

## Detail stage (only if it passes; reported, decides nothing)

- **Each major drop**, seen and unseen: sale date and level, buy-back date and level, plain rule's buy-back date and level, and the difference.
- **By decade:** return and worst loss for the candidate, `plain` and holding.
- **Time in the market**, number of switches, share of gains taxed as short-term, total tax.
- **How sharp the result is:** neighbours of the chosen parameter (for example bounce 5% and 15%, or 40- and 60-day averages) and the other three tax-rate pairs. A result that only works at the chosen value is flagged as fragile.
- **Uncertainty:** block-bootstrap interval on the yearly-return difference against `plain`, both periods.
- **On the user's actual choice:** the 60/40 mix from Test 1 with the candidate applied to the stock part only, against plain 60/40 and against 100% stocks with the candidate.
- A short recommendation, and what remains untested (foreign markets, kept unopened).

## Files

| File | Change |
|---|---|
| `src/fund_backtest.py` | Add `reentry_positions(index, rule, window=200, ...)` returning the same nullable-boolean convention as `trend_positions` (True = in stocks at the close of t going forward). `rule="plain"` must reproduce `trend_positions(check="month_end")` exactly |
| `scripts/fetch_french.py` (new) | Download the French zip to `data/funds/french_daily.parquet` (git-ignored); integrity checks; nothing identifying sent |
| `scripts/reentry_test.py` (new) | Selection, gated unseen test, detail stage; writes `data/audit/reentry/` (`selection.csv`, `holdout.csv`, `detail_*.csv`, `summary.md`) |
| `tests/test_reentry.py` (new) | Synthetic tests only |

Reuse: `simulate_taxable`, `trend_positions`, `max_drawdown`, `cagr`, `cash_returns`, `load_fund`, `splice` (`src/fund_backtest.py`); the constants and `_trend_row` pattern in `scripts/fund_backtests.py`; `block_bootstrap_sharpe_diff`'s resampling pattern in `src/vol_sizing.py` for the interval.

## Tests (`tests/test_reentry.py`, no network)

- `plain` equals `trend_positions(check="month_end")` on random series.
- For each rule: changing prices after day t leaves positions up to t+1 unchanged.
- Hand-built V-shaped drop: each rule buys back on the expected day.
- Probation: a new low after an early buy-back sells the next day; probation ends at the first month end above the average; the paused sell check does not fire during probation.
- `daily200` never buys later than `plain`.
- The runner refuses `--open-holdout` without a selection file, and refuses a second opening with a different candidate.

## Build and order

1. Build `reentry_positions`, the runner and tests with one `general-purpose` subagent (`model: opus`). **The French data is not downloaded until the build is finished and reviewed**, so the unseen test cannot run early (the accidental run in the last build must not repeat).
2. I review the diff and run the full test suite.
3. I run the selection on seen data and report it.
4. If a candidate exists: download the French file, run `--open-holdout` once, report the verdict.
5. If it passes: run the detail stage and report in tables.

Approved 2026-12-11. Nothing is committed, branched or pushed unless asked.

## Verification

```text
.venv/Scripts/python -m pytest tests/test_reentry.py -v
.venv/Scripts/python -m pytest tests/ -q
.venv/Scripts/python scripts/reentry_test.py                 # selection only
.venv/Scripts/python scripts/fetch_french.py
.venv/Scripts/python scripts/reentry_test.py --open-holdout   # once
```

Checks: the `plain` row of `selection.csv` reproduces the deciding row of `data/audit/fund_backtests/trend.csv` (8.85% after tax, -23.5% max drawdown, 40 switches); `git status` shows nothing under `data/funds/`.

## Verified before planning (Explore pass, 2026-12-11)

No rule was run on the unseen years; only data-integrity facts were computed.

- **The French file is clean.** 17,883 rows from 1926-07-01 to 1993-02-26, no duplicates, NaNs or sentinel values. Every month has at least 17 rows, so every month-end check exists. The only long gap is the March 1933 bank holiday (12 days; the +15.7% on 1933-03-15 covers the whole closure and is real). The parser keeps rows with an 8-digit date and five fields, which drops the header and the copyright line.
- **Saturdays traded until 1952-05-24.** About 300 rows made a year then, so "200 days" is about 8 months before mid-1952 against 9.5 after, and "252 days" is about 10 months. **Fixed now: all windows count rows, in both periods.** It affects the candidate and `plain` alike; the report states it.
- **Cash in the unseen test is the French T-bill rate**, used directly (`^IRX` starts in 1986). It is rounded to 0.01% a day and is exactly 0 from 1932-04 to 1950-08. Over 1992-2026 it compounds to 2.49% a year against 2.48% for the repo's cash series.
- **Holding gets a tax advantage in the unseen test** that it does not have in the seen period: with no dividend split, holding pays no yearly dividend tax and defers everything to the final sale. This makes the "25% smaller drawdown than holding" condition unaffected, and it does not bias the candidate against `plain` (both trade); it only makes after-tax holding look better. The report states it and shows pre-tax figures beside the after-tax ones.
- **Existing code reproduces the deciding trend row** to floating-point noise (8.849% trend, 9.817% hold, -23.5% / -55.6%, 40 switches). `simulate_taxable` works with zero dividends and a 1926 start. A synthetic start row (1926-06-30, level 1.0) is prepended, as `run_trend` does for 1992-04-27.
- **`reentry_positions` drops into the `_trend_row` pattern** if it returns a nullable-boolean series on the same index with no NA after its first defined day. All five rules start on the same day (the first day the `plain` position is defined); `halfway` uses whatever rows exist if fewer than 252 precede a sale.
- **Reuse:** import `TAX_DECIDING`, `TAX_SENSITIVITY`, `TREND_WINDOW`, `TREND_DD_IMPROVEMENT`, `COST_BPS`, `_md`, `_pct`, `load_all`, `splice_check`, `data_end` from `scripts/fund_backtests.py` (put `scripts/` on `sys.path`, as `scripts/vol_sizing_test.py:31` does). Copy the no-look-ahead test pattern at `tests/test_fund_backtest.py:254`.
- **Git:** `data/funds/french_daily.parquet` is ignored; `data/audit/reentry/*` is not, so results are tracked like the other audits.
- **Seen-data oddity:** VTSMX shows -2.13% on 2001-05-14 and +2.44% the next day, which French data does not. It looks like one bad Yahoo print that cancels out. Left as is; it predates VTI by a month and is noted in the report.
- French data ends 2026-10-30, so it cannot replace the seen-period series; it is used only before 1993-03.
