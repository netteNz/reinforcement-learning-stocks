# Report: `edgar_diff_v2` (lexical breadth test)

**Verdict: CLOSE the EDGAR filing-diff track and skip Phase 4C.** The pre-registered primary trial shows no usable
signal on 150 small/mid caps. The holdout (`>= 2025-11-01`) was never downloaded or unlocked.

Run once on 2026-12-28 from commit `cc10d8e`, CPU only. Rules: `HYPOTHESIS.md`.

## Result (dev, 12 bp per side, 69 rebalances of 21 sessions)

| Trial | Mean IC | IC t | Gross Sharpe | Net Sharpe | Max DD | DSR(9) |
|---|---:|---:|---:|---:|---:|---:|
| **`fulltext_yoy` (primary)** | +0.0036 | +0.38 | +0.118 | **-0.029** | -37.6% | 0.056 |
| `fulltext_yoy_sector` | +0.0041 | +0.52 | +0.413 | +0.236 | -32.0% | 0.172 |
| `v1_breadth` | -0.0001 | -0.02 | -0.104 | -0.319 | -20.2% | 0.011 |

| Decision rule (`fulltext_yoy`) | Needed | Got |
|---|---|---|
| 1. Ask about the holdout | net Sharpe > 1.5, DD better than -35%, DSR(9) > 0.95 | all three fail |
| 2. Plan 4C | IC >= 0.02 with t >= 2, net Sharpe >= 0.5 | all three fail |
| 3. Otherwise close | | **applies** |

## What it means
- **The pilot's IC did not replicate.** v1's own scoring falls from +0.0405 on 25 stocks to -0.0001 on 150 new ones.
- **Better measurement did not rescue it.** Full text, year-ago comparisons and percentile scoring give IC +0.0036.
- **Costs are not the reason.** The primary trial's gross Sharpe is only +0.118.
- **It is not bad luck with the start date.** `fulltext_yoy` has a negative net Sharpe on all 21 rebalance phases.
- **The sector-neutral trial is not a lead.** Its +0.236 is the best of its 21 phases; their mean is -0.040.
- **Precision:** the approximate 95% range for the primary IC is -0.015 to +0.022. That rules out an effect the size of
  the pilot's, but not a very small one.

## Robustness (information only)

| Net Sharpe | `fulltext_yoy` | `fulltext_yoy_sector` | `v1_breadth` |
|---|---:|---:|---:|
| 7 bp per side | +0.032 | +0.310 | -0.230 |
| 22 bp per side | -0.153 | +0.088 | -0.497 |
| Same-session trading | -0.059 | +0.211 | -0.278 |
| 21 phases: mean (min to max) | -0.226 (-0.461 to -0.011) | -0.040 (-0.241 to +0.236) | -0.201 (-0.423 to -0.047) |

| `fulltext_yoy` | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean IC | -0.024 | -0.015 | -0.014 | -0.023 | +0.044 | +0.041 | -0.001 |
| Net return | -2.8% | -12.3% | -12.6% | -5.7% | +16.8% | +15.3% | +0.4% |

2019 and 2025 are partial years. The good 2023-24 stretch was seen after the fact and is not evidence of a regime.

## Data checks
- 4,703 filings, 0 failures, 0 exclusions; 27 to 32 per company. All 150 price histories run to 2025-10-31.
- 602 filings had no year-ago match, 592 of them from 2018, where no earlier filing was in the window. 77 had fewer
  than 30 peers. Signal coverage is 96% of stock-days in 2019 and at least 99.7% after that.
- SEC acceptance times read as UTC matched the filing index page in 9 of 9 sampled filings.
- A separate Spearman IC on the assembled panel, every 21 sessions from June 2020, also found nothing: text distance
  -0.012 (t -1.0), risk words +0.014 (t +1.0).

## Limits
- Survivorship: 34% of the eligible 2019 companies have no current ticker and could not be drawn. The size and direction
  of that bias are unknown.
- Borrow costs are not modelled, which would only lower the results.
- For companies that merged since 2019, prices and filings may follow different merger partners.
- This tests lexical change only. It does not show that an LLM reading would fail, but the pilot's LLM and FinBERT layers
  lowered net Sharpe, and this track's plan made 4C conditional on the lexical result.

## Before the run
Two problems were fixed before any return was computed: the sector trial's ranks tilted small sectors short, and the
first draw contained two commodity ETFs (`DBA`, `DBC`), replaced by the next two names in the same shuffle.

Reproduce: `python experiments/edgar_diff_v2/run_sweep.py --stage all`. Tables: `leaderboard.csv`, `robustness.csv`.
