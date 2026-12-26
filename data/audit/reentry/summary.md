# Buy-back rule test for the 200-day trend rule

Report rebuilt 2026-12-11 from the stages that have run. Plan: `.claude/plans/reentry-rule-test.md`.

## Rules set before the run

Selling is the same for every rule: on each month's last trading day, if the US total-return index closes at or below its 200-day average, sell at the next day's close and hold T-bills. While out, the buy-back test is checked every day and fills at the next day's close. All windows count trading rows.

- `plain`: buy back on a month-end close above the 200-day average (today's rule; the benchmark).
- `daily200`: buy back on any daily close above the 200-day average.
- `ma50`: buy back on a close above its 50-day average.
- `bounce10`: buy back on a close at least 10% above the lowest close since the sale.
- `halfway`: buy back on a close that has regained at least half the fall from the highest close in the 252 days up to the sale decision to the lowest close since the sale.
- Backstop: every rule other than `plain` also buys back whenever `plain`'s condition holds (a month-end close above the 200-day average).

Probation: a buy-back by `ma50`, `bounce10` or `halfway` while the close is still at or below the 200-day average is on probation. During probation the month-end sell check is paused; a close below the lowest close since the original sale sells at the next day's close (stop-out) and the rule is out again, tracking the low from that close; probation ends at the first month-end close above the 200-day average, after which the normal sell rule applies. `daily200` has no probation.

Costs 2 bp per switch. Tax: dividends at the long-term rate, T-bill interest at the ordinary rate, sales by holding period (> 365 days long-term), losses carried forward; deciding rates 24% ordinary / 15% long-term. No parameter is tuned.

Selection (seen data, 1993 onward): the candidate is the non-plain rule with the highest after-tax yearly return after the final sale among those whose max drawdown is at least 25% smaller than holding's. If none qualifies, or the best does not beat `plain` after tax, the rule is parked and the unseen data stays unopened.

Unseen test (1926-07 to 1993-02-26, run once, candidate only, against `plain` and holding). PASS needs all three:
1. after-tax yearly return (after the final sale) at least 0.3 points above `plain`;
2. max drawdown no more than 5 points deeper than `plain`'s;
3. max drawdown at least 25% smaller than holding's (|drawdown| <= 0.75 x holding's).
Otherwise FAIL: the rule is parked and the detail stage does not run.

## Stage 1: selection on seen data

Run 2026-12-11. US stocks (spliced VTSMX/VTI total return), 1993-03-01..2026-11-30; every rule and holding start on 1993-03-01, the first day the `plain` position is defined. After tax at 24%/15%; tax paid in units of the start value. Eligible = max drawdown within 41.7% (0.75 x holding's 55.6%).

| rule | after tax, after final sale | after tax, before final sale | pre-tax | max drawdown (after tax) | max drawdown (pre-tax) | switches | time in stocks | probation buys | stop-outs | short-term share of gains | tax paid | eligible |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| plain | 8.85% | 8.86% | 10.41% | -23.5% | -20.9% | 40 | 77.4% | 0 | 0 | 16.0% | 3.275 | - |
| daily200 | 8.16% | 8.24% | 9.64% | -33.3% | -33.3% | 76 | 83.5% | 0 | 0 | 26.1% | 2.724 | yes |
| ma50 | 8.66% | 8.71% | 10.17% | -46.0% | -44.7% | 62 | 90.8% | 25 | 10 | 24.4% | 3.171 | no |
| bounce10 | 7.91% | 7.92% | 9.33% | -52.3% | -50.6% | 62 | 88.1% | 19 | 9 | 30.1% | 2.554 | no |
| halfway | 8.89% | 8.95% | 10.44% | -37.9% | -33.8% | 52 | 82.2% | 10 | 3 | 19.9% | 3.367 | yes |
| hold | 9.82% | 10.26% | 10.56% | -55.6% | -55.4% | 0 | 100.0% | 0 | 0 | 0.0% | 3.985 | - |

**Selection: CANDIDATE: halfway**

## Stage 2: unseen test

Opened 2026-12-11 (last run 2026-12-11) for `halfway` only. Ken French daily market total return and T-bill rate, 1927-04-01..1993-02-26 (start row 1926-06-30 at 1.0). All return is treated as price gain (no dividend split), taxed at 24%/15%; pre-tax figures beside.

| rule | after tax, after final sale | after tax, before final sale | pre-tax | max drawdown (after tax) | max drawdown (pre-tax) | switches | time in stocks | probation buys | stop-outs | short-term share of gains | tax paid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| halfway | 8.58% | 8.64% | 10.09% | -60.6% | -57.9% | 110 | 73.5% | 11 | 0 | 1.9% | 43.769 |
| plain | 7.65% | 7.70% | 9.02% | -59.0% | -56.2% | 100 | 69.7% | 0 | 0 | 1.3% | 25.378 |
| hold | 9.54% | 9.81% | 9.81% | -84.1% | -84.1% | 0 | 100.0% | 0 | 0 | 0.0% | 71.222 |

- after-tax return at least 0.3 points above plain: 8.58% against a limit of 7.95%: **met**.
- max drawdown no more than 5 points deeper than plain: -60.57% against a limit of -64.04%: **met**.
- max drawdown at least 25% smaller than holding: -60.57% against a limit of -63.06%: **met**.

**Verdict: PASS**

## Detail (reported; decides nothing)

### Out-spells of `plain` with a fall of at least 15% from the pre-sale high

Levels are the total-return index (1.0 on each period's start row). 'Candidate below plain' is how far below (+) or above (-) plain's buy-back level the candidate's last buy-back of the spell was. All spells are in detail_spells.csv.

**seen**

| sale fill | level | low (date) | fall from pre-sale high | plain buy-back | candidate first buy | candidate stop-outs / month-end sells | candidate final buy | candidate below plain |
|---|---|---|---|---|---|---|---|---|
| 1998-09-01 | 2.549 | 2.427 (1998-10-08) | -22.0% | 1998-11-02 @ 2.864 | 1998-10-30 @ 2.823 | 0 / 0 | 1998-10-30 @ 2.823 | 1.4% |
| 2000-11-01 | 3.835 | 2.614 (2001-09-21) | -38.2% | 2002-04-01 @ 3.166 | 2002-04-01 @ 3.166 | 0 / 0 | 2002-04-01 @ 3.166 | 0.0% |
| 2002-05-01 | 3.048 | 2.185 (2002-10-09) | -38.3% | 2003-05-01 @ 2.607 | 2003-05-01 @ 2.607 | 0 / 0 | 2003-05-01 @ 2.607 | 0.0% |
| 2008-01-02 | 4.705 | 2.260 (2009-03-09) | -55.5% | 2009-06-01 @ 3.207 | 2008-05-05 @ 4.598 | 1 / 0 | 2009-06-01 @ 3.207 | 0.0% |
| 2010-07-01 | 3.622 | 3.605 (2010-07-02) | -16.2% | 2010-10-01 @ 4.080 | 2010-08-03 @ 3.956 | 0 / 1 | 2010-09-21 @ 4.043 | 0.9% |
| 2011-09-01 | 4.379 | 3.958 (2011-10-03) | -20.3% | 2012-01-03 @ 4.651 | 2011-10-24 @ 4.562 | 0 / 0 | 2011-10-24 @ 4.562 | 1.9% |
| 2016-01-04 | 7.929 | 7.144 (2016-02-11) | -15.1% | 2016-04-01 @ 8.179 | 2016-03-03 @ 7.851 | 0 / 0 | 2016-03-03 @ 7.851 | 4.0% |
| 2018-11-01 | 11.387 | 9.784 (2018-12-24) | -20.0% | 2019-03-01 @ 11.804 | 2018-12-04 @ 11.240 | 0 / 1 | 2019-01-31 @ 11.323 | 4.1% |
| 2020-03-02 | 13.052 | 9.323 (2020-03-23) | -35.0% | 2020-06-01 @ 12.956 | 2020-04-15 @ 11.600 | 0 / 0 | 2020-04-15 @ 11.600 | 10.5% |
| 2022-02-01 | 19.634 | 15.580 (2022-10-12) | -25.4% | 2022-12-01 @ 17.742 | 2022-03-23 @ 19.298 | 2 / 0 | 2022-12-01 @ 17.742 | 0.0% |
| 2023-01-03 | 16.625 | 16.576 (2023-01-05) | -20.6% | 2023-02-01 @ 18.066 | 2023-02-01 @ 18.066 | 0 / 0 | 2023-02-01 @ 18.066 | 0.0% |
| 2025-04-01 | 24.876 | 21.988 (2025-04-08) | -19.3% | 2025-06-02 @ 26.282 | 2025-05-02 @ 25.149 | 0 / 0 | 2025-05-02 @ 25.149 | 4.3% |

**unseen**

| sale fill | level | low (date) | fall from pre-sale high | plain buy-back | candidate first buy | candidate stop-outs / month-end sells | candidate final buy | candidate below plain |
|---|---|---|---|---|---|---|---|---|
| 1929-11-04 | 1.841 | 1.427 (1929-11-13) | -43.7% | 1930-06-02 @ 1.927 | 1930-03-31 @ 1.995 | 0 / 0 | 1930-03-31 @ 1.995 | -3.5% |
| 1930-07-01 | 1.614 | 0.404 (1932-07-08) | -84.1% | 1932-09-01 @ 0.748 | 1932-09-01 @ 0.748 | 0 / 0 | 1932-09-01 @ 0.748 | 0.0% |
| 1933-03-01 | 0.538 | 0.528 (1933-03-02) | -35.2% | 1933-05-01 @ 0.768 | 1933-04-21 @ 0.683 | 0 / 0 | 1933-04-21 @ 0.683 | 11.1% |
| 1933-11-01 | 0.872 | 0.872 (1933-11-01) | -24.6% | 1933-12-01 @ 0.952 | 1933-12-01 @ 0.952 | 0 / 0 | 1933-12-01 @ 0.952 | 0.0% |
| 1934-06-01 | 0.946 | 0.855 (1934-07-26) | -25.4% | 1934-12-01 @ 0.991 | 1934-12-01 @ 0.991 | 0 / 0 | 1934-12-01 @ 0.991 | 0.0% |
| 1935-03-01 | 0.947 | 0.876 (1935-03-14) | -18.0% | 1935-05-01 @ 0.986 | 1935-04-16 @ 0.974 | 0 / 0 | 1935-04-16 @ 0.974 | 1.3% |
| 1937-05-01 | 1.844 | 1.715 (1937-06-28) | -16.5% | 1937-08-02 @ 1.908 | 1937-07-20 @ 1.908 | 0 / 0 | 1937-07-20 @ 1.908 | 0.0% |
| 1937-09-01 | 1.770 | 1.005 (1938-03-31) | -51.0% | 1938-07-01 @ 1.405 | 1938-07-01 @ 1.405 | 0 / 0 | 1938-07-01 @ 1.405 | 0.0% |
| 1939-04-01 | 1.388 | 1.271 (1939-04-08) | -21.7% | 1939-08-01 @ 1.517 | 1939-05-31 @ 1.453 | 0 / 0 | 1939-05-31 @ 1.453 | 4.2% |
| 1940-06-01 | 1.286 | 1.251 (1940-06-10) | -26.1% | 1940-11-01 @ 1.532 | 1940-09-05 @ 1.504 | 0 / 0 | 1940-09-05 @ 1.504 | 1.8% |
| 1941-02-01 | 1.445 | 1.364 (1941-05-01) | -19.4% | 1941-07-01 @ 1.461 | 1941-07-01 @ 1.461 | 0 / 0 | 1941-07-01 @ 1.461 | 0.0% |
| 1941-11-01 | 1.458 | 1.163 (1942-04-28) | -26.0% | 1942-08-01 @ 1.342 | 1942-07-10 @ 1.368 | 0 / 0 | 1942-07-10 @ 1.368 | -2.0% |
| 1946-09-03 | 3.149 | 2.775 (1947-05-17) | -28.3% | 1947-07-01 @ 3.118 | 1947-07-01 @ 3.118 | 0 / 0 | 1947-07-01 @ 3.118 | 0.0% |
| 1948-12-01 | 3.218 | 3.032 (1949-06-13) | -16.6% | 1949-08-01 @ 3.351 | 1949-07-27 @ 3.343 | 0 / 0 | 1949-07-27 @ 3.343 | 0.3% |
| 1957-09-03 | 14.281 | 12.184 (1957-10-22) | -20.7% | 1958-05-01 @ 13.993 | 1958-04-22 @ 13.762 | 0 / 0 | 1958-04-22 @ 13.762 | 1.7% |
| 1962-05-01 | 24.728 | 19.682 (1962-06-26) | -27.7% | 1962-12-03 @ 23.623 | 1962-11-28 @ 23.659 | 0 / 0 | 1962-11-28 @ 23.659 | -0.2% |
| 1966-06-01 | 36.433 | 31.194 (1966-10-07) | -20.3% | 1967-02-01 @ 37.931 | 1966-11-17 @ 35.146 | 0 / 0 | 1966-11-17 @ 35.146 | 7.3% |
| 1969-07-01 | 47.744 | 33.673 (1970-05-26) | -36.8% | 1970-10-01 @ 42.039 | 1969-10-23 @ 48.266 | 0 / 1 | 1970-10-01 @ 42.039 | 0.0% |
| 1973-03-01 | 57.477 | 51.125 (1973-07-06) | -19.3% | 1973-10-01 @ 56.624 | 1973-10-01 @ 56.624 | 0 / 0 | 1973-10-01 @ 56.624 | 0.0% |
| 1973-12-03 | 48.730 | 32.849 (1974-10-03) | -48.2% | 1975-02-03 @ 42.148 | 1975-02-03 @ 42.148 | 0 / 0 | 1975-02-03 @ 42.148 | 0.0% |
| 1978-11-01 | 66.099 | 63.411 (1978-11-14) | -15.2% | 1979-02-01 @ 70.000 | 1979-01-10 @ 68.841 | 0 / 0 | 1979-01-10 @ 68.841 | 1.7% |
| 1980-04-01 | 77.544 | 76.293 (1980-04-21) | -16.0% | 1980-05-01 @ 80.794 | 1980-05-01 @ 80.794 | 0 / 0 | 1980-05-01 @ 80.794 | 0.0% |
| 1981-09-01 | 105.222 | 95.686 (1981-09-25) | -16.2% | 1981-12-01 @ 109.209 | 1981-11-03 @ 107.349 | 0 / 0 | 1981-11-03 @ 107.349 | 1.7% |
| 1982-01-04 | 106.581 | 91.120 (1982-08-12) | -20.2% | 1982-09-01 @ 105.234 | 1982-04-27 @ 103.277 | 0 / 1 | 1982-08-26 @ 105.309 | -0.1% |
| 1987-11-02 | 261.920 | 232.047 (1987-12-04) | -33.1% | 1988-07-01 @ 293.785 | 1988-06-09 @ 289.800 | 0 / 0 | 1988-06-09 @ 289.800 | 1.4% |
| 1990-09-04 | 356.297 | 323.823 (1990-10-11) | -20.8% | 1991-02-01 @ 384.868 | 1990-12-24 @ 365.565 | 0 / 0 | 1990-12-24 @ 365.565 | 5.0% |

### By decade (pre-tax, slices of the full-period runs)

| period | decade | span | return cand | return plain | return hold | max dd cand | max dd plain | max dd hold |
|---|---|---|---|---|---|---|---|---|
| seen | 1990s | 1993-03-01..1999-12-31 | 16.14% | 16.18% | 20.27% | -20.9% | -20.9% | -22.0% |
| seen | 2000s | 1999-12-31..2009-12-31 | 7.08% | 7.84% | -0.21% | -19.9% | -15.6% | -55.4% |
| seen | 2010s | 2009-12-31..2019-12-31 | 9.60% | 8.92% | 13.43% | -21.3% | -18.5% | -20.3% |
| seen | 2020s | 2019-12-31..2026-11-30 | 11.10% | 10.77% | 13.70% | -33.8% | -16.5% | -35.0% |
| unseen | 1920s | 1927-04-01..1929-12-31 | 18.89% | 18.89% | 15.46% | -35.6% | -35.6% | -43.7% |
| unseen | 1930s | 1929-12-31..1939-12-30 | 2.48% | 0.67% | -0.45% | -44.1% | -40.7% | -80.2% |
| unseen | 1940s | 1939-12-30..1949-12-31 | 6.45% | 6.08% | 9.08% | -29.2% | -29.1% | -31.3% |
| unseen | 1950s | 1949-12-31..1959-12-31 | 16.69% | 16.11% | 18.18% | -14.5% | -15.4% | -20.7% |
| unseen | 1960s | 1959-12-31..1969-12-31 | 8.84% | 7.44% | 8.28% | -14.2% | -14.2% | -27.7% |
| unseen | 1970s | 1969-12-31..1979-12-31 | 8.70% | 7.72% | 6.06% | -18.8% | -18.8% | -48.2% |
| unseen | 1980s | 1979-12-31..1989-12-29 | 16.15% | 14.95% | 16.80% | -32.3% | -32.3% | -33.1% |
| unseen | 1990s | 1989-12-29..1993-02-26 | 8.85% | 6.89% | 11.32% | -20.2% | -21.1% | -20.8% |

### Sensitivity: neighbouring parameters and tax rates

Return is after the final sale (pre-tax where marked). Fragile = the candidate no longer beats `plain`.

| period | parameter | tax | candidate | plain | difference | max dd candidate / plain | fragile |
|---|---|---|---|---|---|---|---|
| seen | retrace=0.5 (chosen) | 24/15 | 8.89% | 8.85% | +0.05 pts | -37.9% / -23.5% | no |
| seen | retrace=0.33 | 24/15 | 8.03% | 8.85% | -0.82 pts | -51.8% / -23.5% | FRAGILE |
| seen | retrace=0.67 | 24/15 | 9.20% | 8.85% | +0.35 pts | -23.6% / -23.5% | no |
| seen | retrace=0.5 (chosen) | 22/15 | 8.92% | 8.88% | +0.04 pts | -37.9% / -23.5% | no |
| seen | retrace=0.33 | 22/15 | 8.07% | 8.88% | -0.81 pts | -51.7% / -23.5% | FRAGILE |
| seen | retrace=0.67 | 22/15 | 9.23% | 8.88% | +0.35 pts | -23.6% / -23.5% | no |
| seen | retrace=0.5 (chosen) | 32/15 | 8.78% | 8.73% | +0.05 pts | -38.0% / -23.5% | no |
| seen | retrace=0.33 | 32/15 | 7.87% | 8.73% | -0.86 pts | -51.9% / -23.5% | FRAGILE |
| seen | retrace=0.67 | 32/15 | 9.05% | 8.73% | +0.32 pts | -23.6% / -23.5% | no |
| seen | retrace=0.5 (chosen) | 35/18.8 | 8.42% | 8.38% | +0.05 pts | -39.0% / -24.9% | no |
| seen | retrace=0.33 | 35/18.8 | 7.55% | 8.38% | -0.82 pts | -52.1% / -24.9% | FRAGILE |
| seen | retrace=0.67 | 35/18.8 | 8.68% | 8.38% | +0.30 pts | -25.0% / -24.9% | no |
| unseen | retrace=0.5 (chosen) | 24/15 | 8.58% | 7.65% | +0.93 pts | -60.6% / -59.0% | no |
| unseen | retrace=0.33 | 24/15 | 8.62% | 7.65% | +0.97 pts | -62.6% / -59.0% | no |
| unseen | retrace=0.67 | 24/15 | 8.06% | 7.65% | +0.41 pts | -59.0% / -59.0% | no |
| unseen | retrace=0.5 (chosen) | pre-tax | 10.09% | 9.02% | +1.07 pts | -57.9% / -56.2% | no |
| unseen | retrace=0.33 | pre-tax | 10.10% | 9.02% | +1.08 pts | -60.1% / -56.2% | no |
| unseen | retrace=0.67 | pre-tax | 9.49% | 9.02% | +0.47 pts | -56.2% / -56.2% | no |

### Uncertainty: pre-tax yearly return, candidate minus plain

95% moving-block bootstrap on paired daily strategy returns (63-row blocks, 2000 replicates, seed 0, the same rows drawn for both).

| period | span | difference | 95% interval |
|---|---|---|---|
| seen | 1993-03-01..2026-11-30 | +0.03 pts | [-1.65, +1.64] pts |
| unseen | 1927-04-01..1993-02-26 | +1.07 pts | [+0.37, +1.82] pts |

### On the 60/40 mix (seen period, pre-tax)

Yearly December rebalance; the stock sleeve follows the rule, the bond sleeve is spliced BND/VBMFX.

| portfolio | yearly return | volatility | Sharpe | max drawdown |
|---|---|---|---|---|
| 60/40 held | 8.39% | 9.4% | 0.645 | -34.0% |
| 60/40, plain trend rule on stocks | 8.07% | 6.8% | 0.815 | -14.4% |
| 60/40, candidate on stocks | 8.13% | 7.4% | 0.761 | -25.2% |
| 100% stocks, candidate | 10.44% | 11.5% | 0.709 | -33.8% |
| 100% stocks held | 10.56% | 15.1% | 0.579 | -55.5% |

Time in the market, switches, short-term share of gains and total tax are in the selection and unseen-test tables above.

### Still untested

- Foreign markets (Japan, Canada, UK, Germany): kept unopened for the later design-and-mix step.
- Windows count rows. Saturdays traded until 1952-05-24, so 200 rows was about 8 months before mid-1952 against about 9.5 after.
- The unseen test has no dividend/price split: all return is treated as price gain, so holding defers all tax to the final sale there.
- The unseen T-bill series is rounded to 0.01% a day and is 0 from 1932-04 to 1950-08.
- The fast rules also buy on the `plain` condition as a backstop.

