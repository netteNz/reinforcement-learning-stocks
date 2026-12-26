# Buy-back rule `halfway` on foreign markets

Run 2026-12-11 (opened 2026-12-11); data end 2026-10-30. Plan: `.claude/plans/reentry-foreign-test.md`.

## Rules set before the run

Markets and start dates (set from data-quality checks only, before any rule was run). Daily `Close` in local currency from the start date to 2026-10-30. Each rule's test period starts on the first day the `plain` position is defined (the first month-end with a 200-row average, plus one row).

| market | index | data from | why that date |
|---|---|---|---|
| Japan | `^N225` | 1978-01-04 | earlier years have stale prices (up to 18% of days unchanged; all of April 1972 at one value) |
| Canada | `^GSPTSE` | 1979-06-29 | first row of the index's history |
| UK | `^FTSE` | 1984-01-03 | first row of the index's history |
| Australia | `^AORD` | 1985-01-02 | 1984 is a part year with stale days |
| Hong Kong | `^HSI` | 1986-12-31 | first row of the index's history |
| Germany | `^GDAXI` | 1987-12-30 | first row of the index's history |
| France | `^FCHI` | 1990-03-01 | first row of the index's history |

Selling is the same for both rules: on each month's last trading day, if the index closes at or below its 200-day average, sell at the next day's close and hold cash. While out, the buy-back test is checked every day and fills at the next day's close. All windows count trading rows.

- `plain`: buy back on a month-end close above the 200-day average (today's rule; the benchmark).
- `halfway`: buy back on a close that has regained at least half the fall from the highest close in the 252 days up to the sale decision to the lowest close since the sale; it also buys back whenever `plain`'s condition holds. A buy-back while the close is still at or below the 200-day average is on probation: the month-end sell check is paused, a close below the lowest close since the sale sells at the next close (stop-out), and probation ends at the first month-end close above the average.

Per market, `halfway` wins if both hold (after tax, return after the final sale):
1. its yearly return is at least 0.3 points above `plain`'s;
2. its max drawdown is no more than 5 points deeper than `plain`'s.

Overall PASS needs both: wins in at least 5 of the 7 markets, and the mean after-tax return difference across all 7 markets at least +0.3 points. Anything else is FAIL. Boundaries are inclusive. No other rule or parameter is run on this data.

Costs 2 bp per switch. Tax at 24% ordinary / 15% long-term as a common yardstick: T-bill interest at the ordinary rate, sales by holding period (> 365 days long-term), losses carried forward; pre-tax figures are reported beside. Cash is the US T-bill (Ken French daily `rf`) for every market, compounded between each market's own trading days. No dividends except Germany (`^GDAXI` is a total-return index); all return is treated as price gain.

## Results by market

After tax at 24%/15%, yearly return after the final sale; max drawdown on the after-tax value. Difference = `halfway` minus `plain`. Figures are rounded for display; the tests use the unrounded values in markets.csv.

| market | period | halfway after tax | plain after tax | hold after tax | difference | halfway max dd | plain max dd | hold max dd | win |
|---|---|---|---|---|---|---|---|---|---|
| Japan | 1978-11-01..2026-10-30 | 5.54% | 5.51% | 4.76% | +0.03 pts | -40.6% | -42.8% | -81.9% | no |
| Canada | 1980-05-01..2026-10-30 | 6.18% | 6.00% | 6.19% | +0.18 pts | -32.7% | -32.1% | -50.0% | no |
| UK | 1984-11-01..2026-10-30 | 3.83% | 3.62% | 5.08% | +0.21 pts | -34.1% | -43.9% | -52.6% | no |
| Australia | 1985-11-01..2026-10-30 | 3.91% | 3.31% | 5.03% | +0.60 pts | -49.1% | -49.1% | -54.6% | yes |
| Hong Kong | 1987-11-02..2026-10-30 | 4.54% | 4.31% | 5.84% | +0.23 pts | -50.3% | -51.1% | -65.2% | no |
| Germany | 1988-11-01..2026-10-30 | 7.17% | 6.91% | 7.74% | +0.26 pts | -38.0% | -37.3% | -72.7% | no |
| France | 1991-01-02..2026-10-30 | 3.20% | 3.74% | 4.38% | -0.54 pts | -42.9% | -33.9% | -65.3% | no |

- Wins: 1 of 7 markets (needs at least 5): **not met**.
- Mean after-tax difference across the 7 markets: +0.14 pts (needs at least +0.30 pts): **not met**.

**Verdict: FAIL**

## Reported only (decides nothing)

### Pre-tax returns, drawdown against holding, activity

'Cut vs hold' = after-tax max drawdown at least 25% smaller than holding's.

| market | halfway pre-tax | plain pre-tax | hold pre-tax | halfway cut vs hold | plain cut vs hold | switches halfway / plain | time in stocks halfway / plain | halfway probation buys / stop-outs |
|---|---|---|---|---|---|---|---|---|
| Japan | 6.55% | 6.54% | 5.08% | yes | yes | 90 / 82 | 66.5% / 62.6% | 8 / 2 |
| Canada | 7.40% | 7.18% | 6.54% | yes | yes | 90 / 80 | 74.6% / 70.1% | 9 / 2 |
| UK | 4.64% | 4.41% | 5.44% | yes | no | 98 / 86 | 75.1% / 69.4% | 8 / 1 |
| Australia | 4.67% | 4.04% | 5.40% | no | no | 87 / 77 | 75.7% / 70.6% | 10 / 1 |
| Hong Kong | 5.45% | 5.15% | 6.23% | no | no | 78 / 68 | 64.0% / 60.8% | 4 / 0 |
| Germany | 8.43% | 8.14% | 8.17% | yes | yes | 68 / 54 | 77.1% / 70.6% | 10 / 2 |
| France | 3.83% | 4.47% | 4.76% | yes | yes | 88 / 68 | 71.4% / 64.6% | 9 / 3 |

### Before and after 1993-03-01 (pre-tax)

Slices of the full-period pre-tax curves; the later side starts from the last close before the split. A side with less than a year of data is left out.

| market | side | span | halfway | plain | hold |
|---|---|---|---|---|---|
| Japan | before 1993-03-01 | 1978-11-01..1993-02-26 | 11.12% | 11.34% | 7.68% |
| Japan | from 1993-03-01 | 1993-02-26..2026-10-30 | 4.67% | 4.56% | 3.99% |
| Canada | before 1993-03-01 | 1980-05-01..1993-02-26 | 8.32% | 8.70% | 4.87% |
| Canada | from 1993-03-01 | 1993-02-26..2026-10-30 | 7.05% | 6.60% | 7.18% |
| UK | before 1993-03-01 | 1984-11-01..1993-02-26 | 6.75% | 3.80% | 11.51% |
| UK | from 1993-03-01 | 1993-02-26..2026-10-30 | 4.12% | 4.56% | 4.00% |
| Australia | before 1993-03-01 | 1985-11-01..1993-02-26 | 5.65% | 5.60% | 6.07% |
| Australia | from 1993-03-01 | 1993-02-26..2026-10-30 | 4.46% | 3.71% | 5.25% |
| Hong Kong | before 1993-03-01 | 1987-11-02..1993-02-26 | 11.27% | 10.91% | 22.02% |
| Hong Kong | from 1993-03-01 | 1993-02-26..2026-10-30 | 4.56% | 4.27% | 3.93% |
| Germany | before 1993-03-01 | 1988-11-01..1993-02-26 | 5.50% | 4.75% | 6.02% |
| Germany | from 1993-03-01 | 1993-02-26..2026-10-30 | 8.82% | 8.58% | 8.45% |
| France | before 1993-03-01 | 1991-01-02..1993-02-26 | -2.68% | -2.92% | 13.69% |
| France | from 1993-03-01 | 1993-02-26..2026-10-30 | 4.26% | 4.96% | 4.22% |

### Uncertainty: pre-tax yearly return, `halfway` minus `plain`

95% moving-block bootstrap on paired daily strategy returns (63-row blocks, 2000 replicates, seed 0, the same rows drawn for both).

| market | span | difference | 95% interval |
|---|---|---|---|
| Japan | 1978-11-01..2026-10-30 | +0.01 pts | [-1.08, +1.11] pts |
| Canada | 1980-05-01..2026-10-30 | +0.22 pts | [-0.71, +1.09] pts |
| UK | 1984-11-01..2026-10-30 | +0.23 pts | [-1.05, +1.50] pts |
| Australia | 1985-11-01..2026-10-30 | +0.62 pts | [-0.49, +1.67] pts |
| Hong Kong | 1987-11-02..2026-10-30 | +0.30 pts | [-0.44, +1.08] pts |
| Germany | 1988-11-01..2026-10-30 | +0.30 pts | [-1.34, +1.89] pts |
| France | 1991-01-02..2026-10-30 | -0.64 pts | [-2.31, +1.01] pts |

### Out-spells of `plain` with a fall of at least 25% from the pre-sale high

Levels are the price index scaled to 1.0 on each market's start row. 'Candidate below plain' is how far below (+) or above (-) `plain`'s buy-back level `halfway`'s last buy-back of the spell was. All spells are in spells.csv.

| market | sale fill | level | low (date) | fall from pre-sale high | plain buy-back | candidate first buy | candidate stop-outs / month-end sells | candidate final buy | candidate below plain |
|---|---|---|---|---|---|---|---|---|---|
| Japan | 1990-03-01 | 6.950 | 4.154 (1990-10-01) | -48.0% | 1991-04-01 @ 5.343 | 1991-04-01 @ 5.343 | 0 / 0 | 1991-04-01 @ 5.343 | 0.0% |
| Japan | 1991-07-01 | 4.953 | 4.408 (1991-08-19) | -35.3% | 1991-11-01 @ 5.145 | 1991-11-01 @ 5.145 | 0 / 0 | 1991-11-01 @ 5.145 | 0.0% |
| Japan | 1991-12-02 | 4.518 | 2.940 (1992-08-18) | -47.3% | 1993-04-01 @ 3.923 | 1993-04-01 @ 3.923 | 0 / 0 | 1993-04-01 @ 3.923 | 0.0% |
| Japan | 1994-10-03 | 4.037 | 2.976 (1995-07-03) | -32.8% | 1995-09-01 @ 3.722 | 1995-08-17 @ 3.728 | 0 / 0 | 1995-08-17 @ 3.728 | -0.2% |
| Japan | 1997-09-01 | 3.692 | 3.012 (1998-01-12) | -32.1% | 1998-08-03 @ 3.321 | 1998-08-03 @ 3.321 | 0 / 0 | 1998-08-03 @ 3.321 | 0.0% |
| Japan | 1998-09-01 | 2.952 | 2.646 (1998-10-09) | -31.5% | 1999-04-01 @ 3.354 | 1999-03-17 @ 3.342 | 0 / 0 | 1999-03-17 @ 3.342 | 0.4% |
| Japan | 2000-05-01 | 3.780 | 1.935 (2002-02-06) | -54.8% | 2002-04-01 @ 2.266 | 2002-04-01 @ 2.266 | 0 / 0 | 2002-04-01 @ 2.266 | 0.0% |
| Japan | 2002-07-01 | 2.177 | 1.563 (2003-04-28) | -41.7% | 2003-07-01 @ 1.906 | 2003-07-01 @ 1.906 | 0 / 0 | 2003-07-01 @ 1.906 | 0.0% |
| Japan | 2007-08-01 | 3.466 | 1.449 (2009-03-10) | -61.4% | 2009-06-01 @ 1.988 | 2007-09-28 @ 3.448 | 1 / 0 | 2009-06-01 @ 1.988 | 0.0% |
| Japan | 2016-01-04 | 3.790 | 3.072 (2016-06-24) | -28.3% | 2016-11-01 @ 3.583 | 2016-11-01 @ 3.583 | 0 / 0 | 2016-11-01 @ 3.583 | 0.0% |
| Japan | 2020-03-02 | 4.385 | 3.400 (2020-03-19) | -31.3% | 2020-06-01 @ 4.532 | 2020-05-12 @ 4.184 | 0 / 0 | 2020-05-12 @ 4.184 | 7.7% |
| Japan | 2025-03-03 | 7.762 | 6.396 (2025-04-07) | -26.3% | 2025-06-02 @ 7.697 | 2025-05-07 @ 7.556 | 0 / 0 | 2025-05-07 @ 7.556 | 1.8% |
| Canada | 1981-08-04 | 1.380 | 0.832 (1982-07-08) | -44.0% | 1982-10-01 @ 0.983 | 1981-08-13 @ 1.442 | 0 / 1 | 1982-10-01 @ 0.983 | 0.0% |
| Canada | 1987-11-02 | 1.903 | 1.757 (1987-11-10) | -30.9% | 1988-07-04 @ 2.128 | 1988-07-04 @ 2.128 | 0 / 0 | 1988-07-04 @ 2.128 | 0.0% |
| Canada | 1990-02-01 | 2.292 | 1.860 (1990-10-16) | -25.5% | 1991-03-01 @ 2.145 | 1991-02-19 @ 2.182 | 0 / 0 | 1991-02-19 @ 2.182 | -1.7% |
| Canada | 1998-08-04 | 4.143 | 3.297 (1998-10-05) | -31.8% | 1999-02-01 @ 4.180 | 1998-11-24 @ 4.060 | 0 / 0 | 1998-11-24 @ 4.060 | 2.9% |
| Canada | 2000-11-01 | 5.928 | 4.024 (2001-09-21) | -42.8% | 2002-01-02 @ 4.725 | 2002-01-02 @ 4.725 | 0 / 0 | 2002-01-02 @ 4.725 | 0.0% |
| Canada | 2002-07-02 | 4.334 | 3.519 (2002-10-09) | -28.4% | 2003-05-01 @ 4.059 | 2003-01-07 @ 4.203 | 0 / 0 | 2003-01-07 @ 4.203 | -3.6% |
| Canada | 2008-10-01 | 7.238 | 4.676 (2009-03-09) | -49.8% | 2009-06-01 @ 6.552 | 2009-06-01 @ 6.552 | 0 / 0 | 2009-06-01 @ 6.552 | 0.0% |
| Canada | 2020-03-02 | 10.228 | 6.938 (2020-03-23) | -37.4% | 2020-08-04 @ 10.114 | 2020-04-28 @ 9.144 | 0 / 0 | 2020-04-28 @ 9.144 | 9.6% |
| UK | 1987-11-02 | 1.728 | 1.569 (1987-11-09) | -35.9% | 1988-07-01 @ 1.863 | 1988-07-01 @ 1.863 | 0 / 0 | 1988-07-01 @ 1.863 | 0.0% |
| UK | 1988-09-01 | 1.735 | 1.735 (1988-09-01) | -27.5% | 1988-10-03 @ 1.807 | 1988-10-03 @ 1.807 | 0 / 0 | 1988-10-03 @ 1.807 | 0.0% |
| UK | 2000-12-01 | 6.186 | 4.445 (2001-09-21) | -36.0% | 2002-04-02 @ 5.265 | 2002-04-02 @ 5.265 | 0 / 0 | 2002-04-02 @ 5.265 | 0.0% |
| UK | 2002-05-01 | 5.138 | 3.295 (2003-03-12) | -45.0% | 2003-05-01 @ 3.890 | 2003-05-01 @ 3.890 | 0 / 0 | 2003-05-01 @ 3.890 | 0.0% |
| UK | 2008-02-01 | 6.044 | 3.521 (2009-03-03) | -47.8% | 2009-06-01 @ 4.517 | 2008-04-24 @ 6.066 | 1 / 0 | 2009-06-01 @ 4.517 | 0.0% |
| UK | 2020-02-03 | 7.345 | 5.006 (2020-03-23) | -35.0% | 2020-12-01 @ 6.401 | 2020-02-07 @ 7.485 | 0 / 1 | 2020-06-04 @ 6.357 | 0.7% |
| Australia | 1987-11-02 | 1.867 | 1.579 (1987-11-11) | -50.1% | 1988-06-01 @ 2.176 | 1988-06-01 @ 2.176 | 0 / 0 | 1988-06-01 @ 2.176 | 0.0% |
| Australia | 1990-03-01 | 2.154 | 1.652 (1991-01-16) | -32.4% | 1991-04-02 @ 1.968 | 1990-07-18 @ 2.216 | 0 / 1 | 1991-04-02 @ 1.968 | 0.0% |
| Australia | 2008-02-01 | 8.069 | 4.268 (2009-03-06) | -54.6% | 2009-07-01 @ 5.312 | 2008-05-20 @ 8.223 | 1 / 0 | 2009-07-01 @ 5.312 | 0.0% |
| Australia | 2020-03-02 | 8.863 | 6.261 (2020-03-23) | -37.1% | 2020-09-01 @ 8.427 | 2020-05-29 @ 8.055 | 0 / 0 | 2020-05-29 @ 8.055 | 4.4% |
| Hong Kong | 1987-11-02 (start) | 0.858 | 0.738 (1987-12-07) | -52.0% | 1988-07-01 @ 1.045 | 1988-07-01 @ 1.045 | 0 / 0 | 1988-07-01 @ 1.045 | 0.0% |
| Hong Kong | 1988-09-01 | 0.947 | 0.941 (1988-10-04) | -38.8% | 1988-11-01 @ 1.018 | 1988-11-01 @ 1.018 | 0 / 0 | 1988-11-01 @ 1.018 | 0.0% |
| Hong Kong | 1989-06-01 | 1.047 | 0.815 (1989-06-05) | -36.7% | 1990-01-02 @ 1.105 | 1989-09-25 @ 1.066 | 0 / 0 | 1989-09-25 @ 1.066 | 3.5% |
| Hong Kong | 1994-05-02 | 3.426 | 3.259 (1994-05-04) | -31.4% | 1994-06-01 @ 3.704 | 1994-06-01 @ 3.704 | 0 / 0 | 1994-06-01 @ 3.704 | 0.0% |
| Hong Kong | 1994-07-01 | 3.362 | 3.269 (1994-07-11) | -31.2% | 1994-09-01 @ 3.851 | 1994-09-01 @ 3.851 | 0 / 0 | 1994-09-01 @ 3.851 | 0.0% |
| Hong Kong | 1994-12-01 | 3.283 | 2.713 (1995-01-23) | -42.9% | 1995-06-01 @ 3.722 | 1995-06-01 @ 3.722 | 0 / 0 | 1995-06-01 @ 3.722 | 0.0% |
| Hong Kong | 1997-11-03 | 4.382 | 2.593 (1998-08-13) | -60.1% | 1998-11-02 @ 3.960 | 1998-11-02 @ 3.960 | 0 / 0 | 1998-11-02 @ 3.960 | 0.0% |
| Hong Kong | 2001-03-01 | 5.591 | 3.479 (2001-09-21) | -51.2% | 2002-05-02 @ 4.587 | 2002-05-02 @ 4.587 | 0 / 0 | 2002-05-02 @ 4.587 | 0.0% |
| Hong Kong | 2002-07-02 | 4.085 | 3.274 (2003-04-25) | -36.3% | 2003-06-02 @ 3.752 | 2003-06-02 @ 3.752 | 0 / 0 | 2003-06-02 @ 3.752 | 0.0% |
| Hong Kong | 2008-02-01 | 9.393 | 8.210 (2008-03-17) | -33.4% | 2008-05-02 @ 10.217 | 2008-05-02 @ 10.217 | 0 / 0 | 2008-05-02 @ 10.217 | 0.0% |
| Hong Kong | 2008-06-02 | 9.668 | 4.289 (2008-10-27) | -65.2% | 2009-06-01 @ 7.355 | 2009-06-01 @ 7.355 | 0 / 0 | 2009-06-01 @ 7.355 | 0.0% |
| Hong Kong | 2011-07-04 | 8.866 | 6.327 (2011-10-04) | -34.9% | 2012-03-01 @ 8.328 | 2012-02-03 @ 8.082 | 0 / 0 | 2012-02-03 @ 8.082 | 3.0% |
| Hong Kong | 2015-08-03 | 9.505 | 7.133 (2016-02-12) | -35.6% | 2016-08-01 @ 8.616 | 2016-08-01 @ 8.616 | 0 / 0 | 2016-08-01 @ 8.616 | 0.0% |
| Hong Kong | 2018-07-03 | 11.115 | 9.573 (2018-10-30) | -25.8% | 2019-02-01 @ 10.875 | 2019-02-01 @ 10.875 | 0 / 0 | 2019-02-01 @ 10.875 | 0.0% |
| Hong Kong | 2020-02-03 | 10.262 | 8.448 (2020-03-23) | -28.1% | 2020-12-01 @ 10.344 | 2020-07-07 @ 10.114 | 0 / 1 | 2020-11-11 @ 10.212 | 1.3% |
| Hong Kong | 2021-08-02 | 10.215 | 5.719 (2022-10-31) | -52.8% | 2023-01-03 @ 7.844 | 2023-01-03 @ 7.844 | 0 / 0 | 2023-01-03 @ 7.844 | 0.0% |
| Hong Kong | 2023-09-04 | 7.337 | 5.825 (2024-01-22) | -34.1% | 2024-05-02 @ 7.089 | 2024-05-02 @ 7.089 | 0 / 0 | 2024-05-02 @ 7.089 | 0.0% |
| Germany | 1990-09-03 | 1.612 | 1.310 (1991-01-15) | -33.0% | 1991-05-02 @ 1.623 | 1991-05-02 @ 1.623 | 0 / 0 | 1991-05-02 @ 1.623 | 0.0% |
| Germany | 1998-09-01 | 4.831 | 3.842 (1998-10-08) | -37.6% | 1999-02-01 @ 5.213 | 1998-11-24 @ 4.929 | 0 / 0 | 1998-11-24 @ 4.929 | 5.4% |
| Germany | 2000-10-02 | 6.827 | 3.768 (2001-09-21) | -53.0% | 2002-04-02 @ 5.284 | 2002-04-02 @ 5.284 | 0 / 0 | 2002-04-02 @ 5.284 | 0.0% |
| Germany | 2002-05-02 | 4.939 | 2.192 (2003-03-12) | -64.9% | 2003-06-02 @ 3.049 | 2003-06-02 @ 3.049 | 0 / 0 | 2003-06-02 @ 3.049 | 0.0% |
| Germany | 2008-02-01 | 6.933 | 3.647 (2009-03-06) | -54.8% | 2009-06-01 @ 5.116 | 2008-05-19 @ 7.189 | 1 / 0 | 2009-06-01 @ 5.116 | 0.0% |
| Germany | 2011-09-01 | 5.701 | 5.046 (2011-09-12) | -32.6% | 2012-02-01 @ 6.582 | 2011-10-28 @ 6.313 | 0 / 0 | 2011-10-28 @ 6.313 | 4.1% |
| Germany | 2016-01-04 | 10.230 | 8.708 (2016-02-11) | -29.3% | 2016-06-01 @ 10.152 | 2016-06-01 @ 10.152 | 0 / 0 | 2016-06-01 @ 10.152 | 0.0% |
| Germany | 2020-03-02 | 11.797 | 8.398 (2020-03-18) | -38.8% | 2020-07-01 @ 12.197 | 2020-05-21 @ 11.009 | 0 / 0 | 2020-05-21 @ 11.009 | 9.7% |
| Germany | 2022-02-01 | 15.539 | 11.914 (2022-09-29) | -26.4% | 2022-12-01 @ 14.415 | 2022-03-30 @ 14.531 | 1 / 0 | 2022-11-11 @ 14.151 | 1.8% |
| France | 1991-01-02 (start) | 0.822 | 0.787 (1991-01-14) | -32.3% | 1991-03-01 @ 0.954 | 1991-03-01 @ 0.954 | 0 / 0 | 1991-03-01 @ 0.954 | 0.0% |
| France | 1994-04-05 | 1.146 | 0.940 (1995-03-13) | -26.9% | 1995-05-02 @ 1.057 | 1994-08-03 @ 1.154 | 1 / 0 | 1995-05-02 @ 1.057 | 0.0% |
| France | 1998-10-01 | 1.658 | 1.616 (1998-10-08) | -32.6% | 1998-12-01 @ 2.013 | 1998-11-05 @ 1.963 | 0 / 0 | 1998-11-05 @ 1.963 | 2.5% |
| France | 2000-12-01 | 3.236 | 1.994 (2001-09-21) | -47.2% | 2002-04-02 @ 2.526 | 2002-04-02 @ 2.526 | 0 / 0 | 2002-04-02 @ 2.526 | 0.0% |
| France | 2002-05-02 | 2.414 | 1.312 (2003-03-12) | -57.8% | 2003-07-01 @ 1.645 | 2003-07-01 @ 1.645 | 0 / 0 | 2003-07-01 @ 1.645 | 0.0% |
| France | 2007-12-03 | 3.073 | 1.375 (2009-03-09) | -59.2% | 2009-08-03 @ 1.898 | 2009-08-03 @ 1.898 | 0 / 0 | 2009-08-03 @ 1.898 | 0.0% |
| France | 2011-08-01 | 1.959 | 1.518 (2011-09-22) | -33.1% | 2012-03-01 @ 1.910 | 2012-02-21 @ 1.892 | 0 / 0 | 2012-02-21 @ 1.892 | 1.0% |
| France | 2012-05-02 | 1.761 | 1.611 (2012-06-01) | -27.3% | 2012-07-02 @ 1.769 | 2012-07-02 @ 1.769 | 0 / 0 | 2012-07-02 @ 1.769 | 0.0% |
| France | 2016-01-04 | 2.469 | 2.127 (2016-02-11) | -26.0% | 2016-09-01 @ 2.423 | 2016-04-21 @ 2.502 | 0 / 0 | 2016-04-21 @ 2.502 | -3.2% |
| France | 2020-03-02 | 2.911 | 2.050 (2020-03-18) | -38.6% | 2020-12-01 @ 3.047 | 2020-06-04 @ 2.736 | 0 / 0 | 2020-06-04 @ 2.736 | 10.2% |

### By decade (pre-tax, slices of the full-period runs)

| market | decade | return halfway | return plain | return hold | max dd halfway | max dd plain | max dd hold |
|---|---|---|---|---|---|---|---|
| Japan | 1970s | 10.20% | 10.20% | 10.20% | -5.6% | -5.6% | -5.6% |
| Japan | 1980s | 17.46% | 17.79% | 19.46% | -17.8% | -17.8% | -21.1% |
| Japan | 1990s | -1.82% | -2.47% | -6.95% | -32.4% | -36.7% | -66.9% |
| Japan | 2000s | 4.90% | 5.54% | -5.68% | -19.8% | -19.0% | -66.1% |
| Japan | 2010s | 3.08% | 2.36% | 8.42% | -35.0% | -34.8% | -28.3% |
| Japan | 2020s | 11.19% | 11.87% | 15.49% | -32.0% | -25.5% | -31.3% |
| Canada | 1980s | 11.55% | 11.92% | 8.07% | -31.0% | -31.0% | -44.0% |
| Canada | 1990s | 8.19% | 8.23% | 7.80% | -17.8% | -18.4% | -31.8% |
| Canada | 2000s | 6.89% | 7.01% | 3.39% | -30.5% | -30.7% | -50.0% |
| Canada | 2010s | 2.55% | 1.39% | 3.81% | -20.6% | -20.1% | -24.4% |
| Canada | 2020s | 8.49% | 8.03% | 11.38% | -30.3% | -19.1% | -37.4% |
| UK | 1980s | 10.47% | 8.34% | 15.38% | -32.7% | -33.3% | -35.9% |
| UK | 1990s | 7.80% | 6.46% | 11.08% | -20.4% | -24.3% | -24.8% |
| UK | 2000s | 3.28% | 4.38% | -2.44% | -25.6% | -19.3% | -52.6% |
| UK | 2010s | 1.07% | 0.00% | 3.37% | -16.4% | -19.3% | -22.1% |
| UK | 2020s | 3.13% | 5.14% | 5.30% | -25.0% | -14.3% | -34.9% |
| Australia | 1980s | 6.50% | 7.20% | 11.58% | -46.7% | -46.7% | -50.1% |
| Australia | 1990s | 6.94% | 6.22% | 6.69% | -17.3% | -17.3% | -29.7% |
| Australia | 2000s | 7.81% | 8.52% | 4.47% | -27.6% | -23.8% | -54.6% |
| Australia | 2010s | 0.28% | -0.82% | 3.37% | -20.0% | -22.8% | -22.5% |
| Australia | 2020s | 2.32% | -0.04% | 4.23% | -18.3% | -23.6% | -37.1% |
| Hong Kong | 1980s | 1.51% | 0.81% | 12.43% | -20.9% | -18.7% | -36.7% |
| Hong Kong | 1990s | 14.51% | 14.40% | 19.58% | -46.6% | -46.6% | -60.1% |
| Hong Kong | 2000s | 6.89% | 6.45% | 2.57% | -33.9% | -33.9% | -65.2% |
| Hong Kong | 2010s | -0.74% | -1.53% | 2.57% | -28.8% | -33.1% | -35.6% |
| Hong Kong | 2020s | 1.34% | 1.84% | -2.75% | -31.4% | -31.4% | -52.8% |
| Germany | 1980s | 30.70% | 30.70% | 30.70% | -16.2% | -16.2% | -16.2% |
| Germany | 1990s | 10.45% | 9.19% | 14.61% | -30.2% | -32.0% | -37.6% |
| Germany | 2000s | 8.21% | 9.93% | -1.54% | -33.6% | -22.3% | -72.7% |
| Germany | 2010s | 4.60% | 3.79% | 8.32% | -34.9% | -32.9% | -32.6% |
| Germany | 2020s | 8.13% | 7.04% | 10.26% | -18.3% | -18.9% | -38.8% |
| France | 1990s | 8.21% | 9.16% | 16.54% | -31.6% | -31.1% | -32.6% |
| France | 2000s | 7.47% | 7.71% | -4.06% | -14.8% | -14.7% | -65.3% |
| France | 2010s | -1.68% | -0.83% | 4.27% | -42.9% | -33.9% | -33.1% |
| France | 2020s | 1.26% | 1.76% | 4.30% | -25.4% | -17.5% | -38.6% |

## Limits

- These markets fall together with the US in global crashes (1987, 2000-02, 2008, 2020), so they are not seven independent tests. Japan after 1990 is the most different path.
- US T-bills stand in for local cash; it affects both rules, `halfway` slightly less because it is out of the market less.
- Missing dividends penalise time in the market, so they work slightly against `halfway`.
- The test spans the late 1970s to 2026, which overlaps in time with the US years already seen, but on different markets.
- Germany's index (`^GDAXI`) includes dividends; the other six are price-only.
- Windows count rows (200-row average, 252-row look-back), not calendar days; these markets trade about 246 to 255 days a year.
- Japan starts in 1978 because earlier prices are stale.

