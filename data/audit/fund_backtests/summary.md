# Fund backtests: stock/bond mix, international, 200-day trend

Run 2026-12-10. Data through 2026-11-30 (last complete month).

## Splice check

Each asset is the older mutual fund up to and including the ETF's first day, the ETF after. Stop rule: monthly correlation below 0.98 or yearly-return gap above 0.3 points.

| asset | etf | fund | fund_from | etf_from (splice) | overlap | days | monthly_corr | cagr_etf | cagr_fund | gap_points | ok |
|---|---|---|---|---|---|---|---|---|---|---|---|
| us | VTI | VTSMX | 1992-04-27 | 2001-06-15 | 2001-06-15..2026-11-30 | 6401 | 0.9994 | 9.51% | 9.40% | 0.108 | yes |
| intl | VXUS | VGTSX | 1996-04-29 | 2011-01-28 | 2011-01-28..2026-11-30 | 3982 | 0.9986 | 6.15% | 6.09% | 0.060 | yes |
| bonds | BND | VBMFX | 1986-12-11 | 2007-04-10 | 2007-04-10..2026-11-30 | 4942 | 0.9858 | 2.93% | 2.85% | 0.078 | yes |

## Rules set before the run

- **Test 2 (international):** PASS if the 20% international blend has a higher Sharpe than 100% US stocks in at least two-thirds of rolling 10-year windows (one per month).
- **Test 3 (trend):** PASS only if the trend rule's max drawdown is at least 25% smaller than buy-and-hold (after-tax daily equity, before the final sale) **and** its after-tax yearly return after the final sale is within 1 point of buy-and-hold's.
- **Test 1 (stock/bond):** no pass rule; the report marks the most stock-heavy mix whose max drawdown stayed within 35%.
- Fixed inputs: 35% drawdown tolerance; 20% deciding international weight; month-end trend check, 200-day average, trade at the next day's close; federal 24% ordinary / 15% long-term with 0% state tax (Florida); yearly rebalance on the last trading day of December; 2 bp cost per unit traded.

## Test 1: US stock / US bond mixes

1992-04-27..2026-11-30. Yearly return compounds over calendar days. Volatility and Sharpe (over 3-month T-bills) from monthly returns. 'After dist. tax' taxes stock dividends at 15% and bond distributions at 24% when paid. Episode losses are the worst peak-to-trough inside 2000-02 (2000-03-01..2002-12-31), 2007-09 (2007-10-01..2009-03-31), 2020 (2020-02-01..2020-04-30), 2022 (2022-01-01..2022-12-31).

| mix (stocks/bonds) | yearly return | after dist. tax | volatility | Sharpe | max drawdown | longest under water (days) | worst year | worst 12m | loss 2000-02 | loss 2007-09 | loss 2020 | loss 2022 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 100/0 | 10.65% | 10.35% | 15.0% | 0.588 | -55.5% | 2385 | -37.0% (2008) | -43.3% | -48.4% | -55.5% | -35.0% | -25.4% |
| 90/10 | 10.17% | 9.79% | 13.5% | 0.605 | -50.5% | 2114 | -32.6% (2008) | -38.9% | -42.8% | -50.5% | -31.7% | -24.3% |
| 80/20 | 9.66% | 9.19% | 12.1% | 0.623 | -45.3% | 1936 | -28.2% (2008) | -34.5% | -36.8% | -45.3% | -28.5% | -23.3% |
| 70/30 | 9.12% | 8.56% | 10.7% | 0.642 | -39.8% | 1695 | -23.8% (2008) | -30.0% | -30.4% | -39.8% | -25.1% | -22.3% |
| 60/40 **<-** | 8.54% | 7.91% | 9.3% | 0.664 | -34.0% | 1230 | -19.5% (2008) | -25.5% | -24.1% | -34.0% | -21.8% | -21.3% |
| 50/50 | 7.93% | 7.22% | 8.0% | 0.686 | -27.9% | 1168 | -16.3% (2022) | -20.9% | -17.9% | -27.9% | -18.6% | -20.3% |
| 40/60 | 7.30% | 6.50% | 6.8% | 0.708 | -21.6% | 1001 | -15.7% (2022) | -16.3% | -11.4% | -21.6% | -15.6% | -19.3% |

**Most stock-heavy mix with max drawdown within 35%: 60/40 (marked <-).**

## Test 2: international

1996-04-29..2026-11-30, 367 monthly returns. International share of the stock allocation, the rest US stocks, yearly rebalance. Window win share is against the 0% (100% US) portfolio.

| international | yearly return | volatility | Sharpe | max drawdown | worst year | 10y windows | share of windows beating 100% US |
|---|---|---|---|---|---|---|---|
| 0% | 10.06% | 15.7% | 0.551 | -55.5% | -37.0% | - | n/a |
| 10% | 9.67% | 15.5% | 0.531 | -55.9% | -37.7% | 248 | 32.3% |
| 20% | 9.28% | 15.5% | 0.509 | -56.4% | -38.4% | 248 | 31.9% |
| 30% | 8.87% | 15.4% | 0.486 | -57.0% | -39.1% | 248 | 31.9% |
| 40% | 8.45% | 15.5% | 0.460 | -57.7% | -39.8% | 248 | 31.0% |

Win share at 20%: **31.9%** (needs >= 66.7%).

**Verdict (20% international): FAIL**

Not deciding: win share at 10%: 32.3%, 30%: 31.9%, 40%: 31.0%.

Non-overlapping 10-year windows from the start:

| start | end | sharpe_blend_20 | sharpe_us |
|---|---|---|---|
| 1996-05-31 | 2006-04-30 | 0.396 | 0.405 |
| 2006-05-31 | 2016-04-30 | 0.384 | 0.450 |
| 2016-05-31 | 2026-04-30 | 0.785 | 0.820 |

Full-period Sharpe difference, 20% blend minus 100% US: -0.041, 95% block-bootstrap interval [-0.084, +0.004] (6-month blocks, 2000 replicates, seed 0; annualized from monthly data).

## Test 3: 200-day trend rule

In: 100% US stocks. Out: T-bills. Both sides start 1993-03-01, the first day the month-end position is defined; halves split at 2010-01-14, each a fresh start. Taxes paid when incurred: dividends at the long-term rate, T-bill interest at the ordinary rate, exits by holding period (> 365 days long-term), losses carried forward. 'After final sale' sells everything on the last day. Tax paid is in units of the starting value (1.0).

| variant | period | trend return (before / after final sale) | hold return (before / after final sale) | max drawdown trend / hold | switches | short-term share of gains | tax paid trend / hold | drawdown rule | return rule |
|---|---|---|---|---|---|---|---|---|---|
| month-end, 24/15 (deciding) | 1993-03-01..2026-11-30 | 8.86% / 8.85% | 10.26% / 9.82% | -23.5% / -55.6% | 40 | 16.0% | 3.275 / 3.985 | yes | yes |
| month-end, 22/15 | 1993-03-01..2026-11-30 | 8.89% / 8.88% | 10.26% / 9.82% | -23.5% / -55.6% | 40 | 16.0% | 3.225 / 3.985 | yes | yes |
| month-end, 32/15 | 1993-03-01..2026-11-30 | 8.75% / 8.73% | 10.26% / 9.82% | -23.5% / -55.6% | 40 | 16.0% | 3.468 / 3.985 | yes | no |
| month-end, 35/18.8 | 1993-03-01..2026-11-30 | 8.39% / 8.38% | 10.18% / 9.62% | -24.9% / -55.7% | 40 | 15.7% | 3.876 / 4.901 | yes | no |
| daily check, 24/15 | 1993-03-01..2026-11-30 | 7.27% / 7.27% | 10.26% / 9.82% | -27.6% / -55.6% | 213 | 28.1% | 2.062 / 3.985 | yes | no |
| month-end, 24/15, first half | 1993-03-01..2010-01-14 | 9.83% / 9.54% | 7.52% / 7.02% | -23.5% / -55.6% | 16 | 32.1% | 0.794 / 0.378 | yes | yes |
| month-end, 24/15, second half | 2010-01-14..2026-11-30 | 8.10% / 8.08% | 13.07% / 12.24% | -20.9% / -35.0% | 24 | 16.5% | 0.538 / 1.062 | yes | no |
| month-end, pre-tax | 1993-03-01..2026-11-30 | 10.41% / 10.41% | 10.56% / 10.56% | -20.9% / -55.4% | 40 | 17.3% | 0.000 / 0.000 | yes | yes |
| daily check, pre-tax | 1993-03-01..2026-11-30 | 8.72% / 8.72% | 10.56% / 10.56% | -23.9% / -55.4% | 213 | 29.3% | 0.000 / 0.000 | yes | no |

- Drawdown rule: trend -23.5% vs hold -55.6%; needs |trend| <= 41.7%: **met**.
- Return rule: trend 8.85% vs hold 9.82% after the final sale; needs >= 8.82%: **met**.

**Verdict (month-end, 24/15): PASS**

## Limits

- Returns are before inflation.
- Test 1 does not tax rebalancing gains.
- Drawdowns use daily closes.
- About three independent 10-year windows exist, so Test 2 is weak evidence either way.
- Pre-ETF history uses the older mutual funds, which cost slightly more than the ETFs.
- Capital-gain distributions are inside Yahoo's dividends, so bond-fund capital gains are taxed at the ordinary rate here, a slight overstatement.
- Reinvested dividends are treated as part of the entry lot (Test 3).
- Losses offset later gains only, never ordinary income.

## Fixes after the first real run

- The first real run happened by accident during the build (2026-12-10), before the code was reviewed. One change followed it: the bold markup of the 'most stock-heavy mix' line in this report. No rule, input or calculation changed, and the numbers are identical.
