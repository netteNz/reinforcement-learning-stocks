# Report: `trend_401k_v1` (paired sell and buy rules in a 401(k))

**Verdict: neither rule passes. Closed 2026-12-29 with the plain mix kept.** Both cut large falls, but not reliably enough to beat a calmer mix.
Rules were locked in commit `35367a8` before any result (`HYPOTHESIS.md`). Run on 2026-12-29.

| Rule | US older | US recent | Foreign markets passed (5 needed) | Result |
|---|---|---|---:|---|
| `fixed` (200-day average) | FAIL | FAIL | 2 of 7 | **FAIL** |
| `learned` | FAIL | FAIL | 1 of 7 | **FAIL** |

## US results, 70/30, contributions from $0
Yearly return on contributions, with the worst drop in brackets. "Plain" is the calmer mix at about equal risk.

| Period | Rule | With the rule | Plain | Holding 70/30 |
|---|---|---:|---:|---:|
| 1938 to 1993 | `fixed` | 9.29% (-30.4%) | 9.26% (-21.8%) | |
| 1927 to 1993 | `fixed` | 8.57% (-41.5%) | | 9.50% (-69.3%) |
| 1947 to 1993 | `learned` | 9.06% (-23.9%) | 9.46% (-21.4%) | 10.35% (-32.3%) |
| 1993 to 2026 | `fixed` | 7.78% (-15.2%) | 7.38% (-25.4%) | 9.08% (-39.3%) |
| 1993 to 2026 | `learned` | 7.38% (-16.3%) | 7.14% (-22.5%) | 9.08% (-39.3%) |

- Drops exclude contributions.
- **The 95% intervals do not measure the pass rule.** They cover the yearly growth gap without contributions, and none excludes
  zero in any market. The pass rule uses the return on contributions, which has no interval here. The two can disagree: for
  `fixed` against the plain mix in 1938 to 1993, the growth gap is -0.30 points a year and the contribution gap is +0.03.
- 80/20 also fails for both rules.
- Over rolling 10-year windows `fixed` beat the plain mix in 62% and holding in 25%. Over 15 years: 68% and 34%.
  These rates only describe the history. The windows overlap, so they are not independent tests and carry no significance.

## Where the gain comes from
Finished US trades since 1927 (`fixed`) or 1947 (`learned`), by how far stocks fell while out:

| Fall while out | `fixed` wins | `learned` wins |
|---|---:|---:|
| Under 10% | 2 of 54 | 9 of 79 |
| 10% to 20% | 4 of 7 | 5 of 9 |
| Over 20% | **10 of 12** | **7 of 8** |

- **All the gain is in a few large bear markets.** For `fixed` since 1993 the four wins are 2000-02, 2002-03, 2008-09 and
  2022, averaging +27% more stock. The 19 losses average -6%.
- **The losses add up to more than the wins.** After every finished trade, `fixed` owned 36% less stock than holding by 1993,
  and 26% less over 1993 to 2026.
- The size of a fall is known only afterwards, so this table is not a filter that could be traded.
- Of the 16 pairs in two periods, one of 32 cases returned more than holding (`drop10/cheaper10` since 1993, +0.2% a year).

## What the learner did
It chose `avg100/above200` (sell under the 100-day average, buy above the 200-day) every year from 1947 to 2026. The crash of
1929-32 dominates the history, so nothing later changed its mind. It won 21 of 96 finished trades.

## After-the-fact check: the result depends on tiny price differences
Not part of the pass rules. Recent US period, rescored on the fund you could own instead of the French market index:

| Stock series | `fixed` | Plain | Holding | `fixed` passes this period |
|---|---:|---:|---:|---|
| French market | 7.78% | 7.38% | 9.08% | No |
| VTSMX, then VTI | 8.25% | 7.25% | 8.93% | Yes |

The two series are 99.5% correlated. In five months they sat on opposite sides of the average by a fraction of a percent, and
those signals moved the stock part's return by about 0.7 points a year. A rule that sensitive to near-ties is hard to rely on.
The overall verdict does not change: `fixed` still fails the older US period and the foreign test.

## Limits
- After the rules were locked, `run.py` changed once: column names in `windows.csv` clashed. A rerun gave an identical
  `comparisons.csv`.
- None of this history was unseen. Foreign indexes mostly lack dividends, which favours the rules, and they still fail.
- T-bills stand in for bonds before 1986-12 and in every foreign market.
- Many 401(k) plans limit frequent trading or have no T-bill fund. Neither is modelled.

## Next step
Per `HYPOTHESIS.md`: keep the plain mix, and try no new rule values, objectives or periods on this data. For smaller drops,
less stock is the simpler tool: about 50% stocks gave 7.4% a year since 1993 with a worst drop of about 25-26%.

Reproduce: `python -m experiments.trend_401k_v1.data`, then `... .run`, then `... .source_check`.
