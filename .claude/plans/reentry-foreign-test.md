# Plan: confirm the `halfway` buy-back rule on foreign markets

## Context

On 2026-12-11 the `halfway` buy-back rule (buy back once the market has regained half its fall) passed its pre-set test on unseen US data, 1927-1993: +0.93 points a year after tax over the plain 200-day rule, with a similar worst loss. Since 1993 it shows no gain and a deeper worst loss (`data/audit/reentry/summary.md`, `recommendation.md`).

The user asked whether an old or different economy is a fair test, then chose to explore it. Foreign markets are the only independent data left, and they have never been opened. This plan runs `halfway` against the plain rule on them, once, with rules fixed in advance.

Outcome: `data/audit/reentry_foreign/summary.md` with a per-market table and one overall verdict: does the gain over the plain rule hold outside the US?

## Data

| Market | Yahoo index | Test starts | Why that date |
|---|---|---|---|
| Japan | `^N225` | 1978-01-04 | Earlier years have stale prices (up to 18% of days unchanged; all of April 1972 at one value) |
| Canada | `^GSPTSE` | 1979-06-29 | First row |
| UK | `^FTSE` | 1984-01-03 | First row |
| Australia | `^AORD` | 1985-01-02 | 1984 is a part year with stale days |
| Hong Kong | `^HSI` | 1986-12-31 | First row |
| Germany | `^GDAXI` | 1987-12-30 | First row |
| France | `^FCHI` | 1990-03-01 | First row |

These start dates were set from data-quality checks only, before any rule was run.

- Daily `Close` in local currency (not `Adj Close`: Canada's differs by an old 0.25% rescaling), each from its start date to 2026-10-30, the end of the cash series.
- The four markets named when this data was set aside, plus three more whose history length was the only thing checked. No rule has been run on any of them.
- **Cash:** the US T-bill rate from `data/funds/french_daily.parquet`, for every market. Local short rates are not available from the sources in use. Foreign and US holidays differ (150 to 870 days per market), so the T-bill return is compounded between each market's own trading days: no interest is lost or invented.
- **No dividends**, except Germany: `^GDAXI` is a total-return index (it runs about 3 points a year ahead of the price-only DAX since 2013). All return is treated as price gain in every market.

## What is fixed before the run

- **Rules:** `plain` and `halfway` exactly as in `src/fund_backtest.py::reentry_path`, with the same settings (200 rows, half the fall, 252-row look-back, probation). No other rule or setting is run.
- **Costs and tax:** 2 bp per switch; 24% / 15% as a common yardstick, with pre-tax figures beside them.
- **Per market, `halfway` "wins" if both hold:**
  - after-tax yearly return at least 0.3 points above `plain`;
  - max drawdown no more than 5 points deeper than `plain`'s.
- **Overall PASS needs both:**
  - wins in at least 5 of the 7 markets;
  - the average after-tax return difference across the 7 markets is at least +0.3 points.
- Anything else is a FAIL: the rule then counts as US-history-only and is not recommended over the plain rule.
- Reported, deciding nothing: whether each rule cut the worst loss by 25% against holding in each market; results before and after 1993; by decade; a bootstrap interval per market; the list of deep drops with buy-back prices.

## Limits stated in the report

- These markets fall together with the US in global crashes (1987, 2000-02, 2008, 2020), so they are not seven independent tests. Japan after 1990 is the most different path.
- US T-bills stand in for local cash; it affects both rules, `halfway` slightly less because it is out of the market less.
- Missing dividends penalise time in the market, so they work slightly against `halfway`.
- The test spans 1965-2026, which overlaps in time with the US years already seen, but on different markets.

## Files

| File | Change |
|---|---|
| `scripts/fetch_foreign.py` (new) | Download the 7 indexes to `data/funds/foreign/` (git-ignored); integrity checks; apply the fixed start date per index |
| `scripts/reentry_foreign.py` (new) | Build one period per market, run `plain`, `halfway` and holding, apply the verdict, write `data/audit/reentry_foreign/` (`markets.csv`, `decades.csv`, `spells.csv`, `bootstrap.csv`, `opened.json`, `summary.md`) |
| `tests/test_reentry_foreign.py` (new) | Synthetic tests: verdict logic (wins counted correctly, both overall conditions), period building from an index, cash alignment on foreign holidays, refusal to run a second time with changed settings |

Reuse from `scripts/reentry_test.py` (imported, not edited): `Period`, `rule_path`, `first_day`, `rule_row`, `strategy_returns`, `block_bootstrap_cagr_diff`, `decades`, `spells`, the table helpers. From `src/fund_backtest.py`: `reentry_path`, `simulate_taxable`, `max_drawdown`, `cagr`. Nothing in `src/` changes.

## Build and order

1. One `general-purpose` subagent (`model: opus`) writes the runner and tests against synthetic data only. **It does not download, and I write the downloader myself afterwards**, so the data cannot be opened during the build (same arrangement as the last build, which worked).
2. I review the diff and run the full test suite.
3. I download the indexes and run the test once.
4. I report the per-market table and the verdict.

Approved 2026-12-11 (build delegated to a subagent, chosen by the user). Nothing is committed, branched or pushed unless asked.

## Verification

```text
.venv/Scripts/python -m pytest tests/test_reentry_foreign.py -v
.venv/Scripts/python -m pytest tests/ -q
.venv/Scripts/python scripts/fetch_foreign.py
.venv/Scripts/python scripts/reentry_foreign.py
```

Checks: `git status` shows nothing under `data/funds/`; each market's holding figures match a plain close-to-close calculation; `opened.json` records the date and the settings.

## Verified before planning (Explore pass, 2026-12-11)

Integrity only. No rule or moving average was run on any of the seven indexes.

- **The data is clean from the start dates above.** No missing or non-positive closes, no duplicate dates, no empty months, no year under 240 rows, no bad-print reversals. The largest one-day moves are all known events (October 1987, Hong Kong's reopening on 1987-10-26 at -33%, Tiananmen, 2008, March 2020).
- **Japan loses 13 years** to stale early prices; it still covers 1978-2026, including the 1989 peak and the 82% fall that followed.
- **Holding, for scale** (local currency, no dividends except Germany): yearly growth between 4.1% (France) and 8.7% (Germany); worst losses from -50% (Canada) to -82% (Japan).
- **Reuse is safe.** Importing `scripts/reentry_test.py` runs no code and writes nothing. `rule_path`, `first_day`, `rule_row`, `strategy_returns`, `block_bootstrap_cagr_diff`, `decades` and `spells` take a `Period` and touch neither files nor the US test's gate. `load_unseen` and `write_summary` are US-specific and are not reused: the new script builds its own periods (start row with zero returns, `price = total` = daily close change, `div_yield = 0`) and writes its own report.
- **The 200-row window fits:** these markets have 246 to 255 trading days a year.
- **Git:** `data/funds/foreign/` is ignored; `data/audit/reentry_foreign/` is tracked like the other results.
- Not verified: that the six non-German indexes exclude dividends (it is their standard definition), and that Germany's index included dividends before 2013 (very likely; it has since 1988).
