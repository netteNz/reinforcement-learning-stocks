# `trend_401k_v1`: can paired sell and buy rules help a 401(k)?

Written 2026-12-29, before any result was computed. Paper only. Nothing here changes `docs/INVESTMENT_POLICY.md`.

## Question
In a tax-free account with monthly contributions, does moving the stock part to T-bills and back beat (a) holding the same
mix and (b) a plain mix with less stock at about the same risk? Two rules are tested:

- **`fixed`**: sell when a month ends below the 200-day average, buy back when one ends above it.
- **`learned`**: each January, pick the sell and buy pair that has worked best so far, using earlier US data only.

## What is a good buy?
In this account the alternative is holding stocks, so the trade is the time spent **out** of them. A sell is only worth
something once there is a buy, so the two are scored together:

> `edge = (T-bill growth while out, after costs) / (stock growth while out, dividends included) - 1`

This is the extra stock you own after the round trip. **Win:** `edge > 0`. The counter is wins out of finished trades. It is
always shown with the average win, average loss and total edge, because many small wins can hide one large loss.

## The pairs (16, plus never selling)

| Sell when a month ends | Buy when a later month ends |
|---|---|
| `avg100`: below the 100-day average | `above50`: above the 50-day average |
| `avg200`: below the 200-day average | `above200`: above the 200-day average |
| `drop10`: 10% or more below the 252-day high | `halfway`: at least half the fall regained |
| `drop20`: 20% or more below the 252-day high | `cheaper10`: 10% or more under the sale price, or above the 200-day average |

- Decided on month-end closes, filled at the next close, 2 bp per switch.
- After a buy, the sell signal must first switch off before it can trigger again. Otherwise buying a dip would sell at once.
- The learner maximises the Sharpe ratio of the stock part over T-bills, from 1927 to the last December. It can choose
  `hold`. Its first choice is for 1947, after about 20 years of data. The win counter is reported, not maximised.

## Data

| Period | Stocks | Bonds |
|---|---|---|
| US older, to 1993-02 | French daily market | T-bills until 1986-12, then VBMFX |
| US recent, 1993-03 to 2026-10 | French daily market | VBMFX, then BND |
| 7 foreign markets, to 2026-10 | Local index, mostly without dividends | US T-bills |

Foreign markets reuse the US choice for that year. Nothing is fitted to them.

**T-bills:** French *monthly* returns spread evenly over each month's sessions until 1986, then the 13-week yield (`^IRX`).
The daily French file is rounded to 0.01% a day, which can misstate a year by about a point.

## Account
Starts at $0. Contributions are monthly and grow with US inflation. New money goes to the underweight part, with a full
rebalance each December. No tax. **70/30 decides**; 80/20 is reported.

**Plain mix at equal risk:** stock weight times `k`, rest in bonds. `k` is the volatility of the rule's stock part divided by
that of stocks over the previous 10 years, reset each January. Foreign markets use the US `k`. A plain mix matched on
full-period volatility is reported as a hindsight check.

## Pass rules (70/30, each rule separately)

| Compared with | Yearly return on contributions | Worst drop (contributions excluded) |
|---|---|---|
| Plain mix at equal risk | at least 0.3 points higher | no more than 5 points deeper |
| Holding the same mix | no more than 0.7 points lower | at least 25% smaller |

A rule passes only if it meets all four in the older US period, the recent US period and at least 5 of 7 foreign markets.
`fixed` is compared with holding from 1927 and with the plain mix from 1938, when 10 years of history exist. `learned` starts in 1947.

Reported only: every 10- and 15-year window, a block bootstrap, results by pair, and edge by size of the market's fall.

## What we already know
- **This is not fresh data.** The 200-day rule has been run on all of these stock series, and the policy lists it as parked.
  What is new: the mix, contributions, the equal-risk comparison and the learned pairs.
- The rule values were chosen by someone who has seen this history, so `learned` is not free of hindsight either.
- Before tax, 60/40 with the fixed rule already beat holding on the drop from 1993 to 2026.
- Missing foreign dividends favour being out of stocks, so a foreign pass is weak evidence and a foreign fail is strong.

## Decision

| Result | Next step |
|---|---|
| A rule passes | Propose a paper log next to the real 401(k). No real money |
| Neither passes | Keep the plain mix. No new rule values, objectives or periods on this data |
