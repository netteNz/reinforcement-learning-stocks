# Reading of the foreign-market test (2026-12-11)

Written by hand after the single run; `summary.md` holds the rules and all tables.

## Verdict: FAIL

`halfway` won in 1 of 7 markets (needed 5). The mean after-tax gain over the plain rule was +0.14 points a year (needed +0.30).

| Market | `halfway` minus `plain`, after tax | Max drawdown `halfway` / `plain` | Win |
|---|---|---|---|
| Japan | +0.03 pts | -40.6% / -42.8% | no |
| Canada | +0.18 pts | -32.7% / -32.1% | no |
| UK | +0.21 pts | -34.1% / -43.9% | no |
| Australia | +0.60 pts | -49.1% / -49.1% | yes |
| Hong Kong | +0.23 pts | -50.3% / -51.1% | no |
| Germany | +0.26 pts | -38.0% / -37.3% | no |
| France | -0.54 pts | -42.9% / -33.9% | no |

## What it means

- **The rule is not recommended over the plain 200-day rule.** That was the consequence fixed before the run.
- **The US 1927-1993 gain (+0.93 points) did not carry over.** Six of seven markets show a small positive difference, but every bootstrap interval spans zero, and the average is about a seventh of the US figure.
- **The result matches the US data since 1993** (+0.03 points pre-tax there). The evidence for a real gain now rests on one market in one era.
- **`halfway` did not make worst losses deeper** in six markets, and cut the UK's by 10 points. France is the exception: 9 points deeper and a lower return.
- **By decade the difference changes sign:** about +0.2 in the 1980s, +0.4 in the 1990s, -0.6 in the 2000s, +0.7 in the 2010s, 0.0 in the 2020s (averages across markets, pre-tax).

## Side finding on the plain rule itself

Against simply holding, after tax, the plain rule returned less in 5 of 7 markets (all but Japan, and Canada within 0.2 points). It cut the worst loss by at least 25% in 4 of 7. Dividends are missing from six of these indexes, which understates holding more than the rule, so the true gap in favour of holding is larger.

## Limits

- The seven markets crash together, so this is fewer than seven independent tests.
- US T-bills stand in for local cash, and six indexes exclude dividends. Both affect the two rules almost equally, so the comparison between them is fair; the comparison with holding is not exact.

## Status

`halfway` is parked. Under the plan agreed on 2026-12-11, the next step after a fail is a freshly designed recovery-buying approach; that has not been started.
