# Hypothesis: `edgar_diff_v2` (lexical breadth test)

- **Status:** pre-registered 2026-12-28, before any return on the v2 universe was computed
- **Market:** `stocks` | **Compute:** CPU only | **Data:** dev only
- **Locked holdout start:** `2025-11-01`

## Question

Does the *Lazy Prices* lexical signal (filings that change a lot from the prior comparable filing
underperform) survive on ~150 small/mid caps, once the pilot's measurement flaws are fixed?

## Pilot flaws being fixed

The v1 pilot (25 stocks) had IC +0.0405 but net Sharpe -0.019. Checks on its dev filings (no returns used):

| Pilot flaw | Evidence |
|---|---|
| Text cut at 40,000 chars | On average only 10.7% of 10-K text and 27.4% of 10-Q text was scored; ~100% truncated |
| 10-Qs compared with the previous quarter | Median TF-IDF distance 0.165 for Q1-vs-prior-Q3, 0.055 for the other 10-Q pairs: a calendar effect, not news |
| 95-day staleness cap | 27.8% of same-company filing gaps are longer, so signals drop out; only 2.8% exceed 130 days |
| Same-session trading | 7.3% of filings are accepted 15:00-16:00 ET, too late to score and trade at that close |
| Failed downloads swallowed | A missing filing silently pairs its neighbours |

## Fixed decisions

**Universe:** 150 US companies, a seeded random draw (seed `20261228`), committed in `universe.csv`
before any return is looked at. Public float $0.5-10B at 2018-06-30, a 10-K filed by 2019-06-30,
NYSE/Nasdaq, not a blank check or commodity pool (SIC 6770, 6221), median daily dollar volume >= $5M over 2019-01-02..2019-06-28 with
>= 100 sessions, each sector under 25% of the slots (at most 37). The v1 25 names are excluded.
Nothing after 2019-06-30 screens a company: no survival, filing-count or return filter.

**Trials (3, taking the EDGAR total to 9):**

| Trial | Text | Compared with | Score | Role |
|---|---|---|---|---|
| `v1_breadth` | first 40,000 chars | previous same-form filing | raw, as v1 `lexical_only` | does breadth alone help? |
| `fulltext_yoy` | full | same form, same period a year earlier | percentile vs trailing-12-month same-form filings | **primary** |
| `fulltext_yoy_sector` | full | as above | as above, ranked within sector | sector-neutral check |

- Year-ago match: same form, `reportDate` nearest one year earlier within 350-380 days, filed earlier.
- Percentile: separately for TF-IDF distance and risk-word delta, among same-form filings of the whole
  universe with `t_eff` in [own - 365d, own); fewer than 30 peers gives no score.
- Composite: mean of the negated cross-sectional ranks of the two components. In the sector trial,
  ranks are centered to average zero in every sector whatever its size, and
  sectors with fewer than 5 eligible names on a date are pooled as `Other`.
- All three: 130-day staleness, trade one session after the v1 `t_eff`, `rebalance_step=21`,
  `purge_bars=22`, `embargo_bars=21`, `n_splits=5`, `top_frac=0.2`, `inverse_vol_col="raw_vol_20d"`,
  `holdout_start="2025-11-01"`.
- **Costs:** 12 bp per side (`fee_bps=2`, `spread_bps=10`).

**Data rules:** filings 10-K/10-Q filed 2018-01-01..2025-10-31; prices 2019-01-02..2025-10-31; panel from
2019-07-01. No price or filing dated after 2025-10-31 is downloaded and the holdout is never unlocked.
Any failed download or filing with under 5,000 characters of cleaned text stops the run before scoring.
The only way past is a committed `excluded_filings.csv` (accession, reason); excluded filings are counted
and never bridged.

## Decision rule (`fulltext_yoy` only, at 12 bp)

1. Net Sharpe > 1.5 **and** max DD better than -35% **and** DSR(9) > 0.95 -> ask the user about a one-time
   holdout test.
2. Else mean IC >= 0.02 with t >= 2 **and** net Sharpe >= 0.5 -> 4C is worth planning.
3. Else -> close the EDGAR track and skip 4C.

The IC t-stat is Newey-West with 21 lags on the daily out-of-sample IC series (21-day labels overlap).
A pass is provisional because of survivorship (below).

## Information only, never used to select

Cost stress at 7 and 22 bp per side, same-session trading (no one-session delay), all 21 rebalance
phases, yearly IC and return, sector exposure.

## Known limits

- **Survivorship bias:** companies acquired, delisted or renamed since 2019 have no current ticker
  (34% of the eligible pool), so they cannot be drawn.
- A June-30 float also misses companies whose 10-K was later amended or replaced in the SEC frame.
- For companies that merged since 2019, Yahoo's price history may follow the other merger partner
  than the SEC filer (`HR` is a candidate); not corrected.
- Ticker, exchange listing and SIC code are today's values, not 2019 values.
- A June-30 float date selects mostly December fiscal year-ends.
- Short borrow cost and borrow availability are not modelled.
- Effective dates use the submissions API acceptance timestamp as v1 reads it (UTC).
