# Report: `crypto_carry_4h_v1` (4h features, learned rankers, about 600 coins)

**Verdict: CLOSE learned ranking for crypto carry.** The primary trial `xgb_rank` fails 5 of 6 pre-registered gates and
does worse than the fixed formula it was meant to beat. This download contains no holdout data (`>= 2025-11-01`).

Scored once on 2026-12-28 from commit `9ca9ba5`, on CUDA. Rules: `HYPOTHESIS.md`, including one amendment made before scoring.

## Result (dev, 5 bp fee + 5 bp spread per side, 1,387 days, 87 to 382 coins a day)

| Trial | Mean IC | Gross Sharpe | Net Sharpe | Max DD | Turnover | DSR(36) |
|---|---:|---:|---:|---:|---:|---:|
| `fixed_carry_taker` (control) | +0.0084 | +2.066 | **+1.253** | -20.9% | 0.370 | 0.614 |
| **`xgb_rank` (primary)** | +0.0808 | +1.141 | **+0.119** | -32.2% | 0.471 | 0.028 |
| `ridge_rank` | +0.0829 | +0.684 | +0.000 | -30.0% | 0.314 | 0.016 |

| Gate (`xgb_rank`) | Needed | Got | |
|---|---|---:|---|
| 1a. Net Sharpe | >= 1.5 | +0.119 | FAIL |
| 1b. Max drawdown | better than -35% | -32.2% | PASS |
| 1c. DSR(36) | >= 0.95 | 0.028 | FAIL |
| 2. Newey-West t vs control (21 lags) | >= 2 | -1.63 | FAIL |
| 3. Net Sharpe outside v1's 56 coins | > 0 | -0.009 | FAIL |
| 4. Net Sharpe at 2x costs | > 0 | -0.904 | FAIL |

## What it means
- **A high IC did not become profit.** Both learned trials have about ten times the control's IC and far lower Sharpe.
  Rank IC covers every coin and ignores the size of moves; the book holds only the top and bottom 20%. Which of those
  matters most was not tested.
- **Costs take most of what is left, but are not the whole story.** They cut `xgb_rank` from +1.141 gross to +0.119 net.
  Its gross Sharpe is still well below the control's +2.066.
- **Trees did not clearly beat a linear model.** `xgb_rank` minus `ridge_rank`: t = +0.52.
- **"Worse than the control" is suggestive, not proven.** t = -1.63. What fails is the claim that it is better.

## Robustness (information only)

| Net Sharpe | `fixed_carry_taker` | `xgb_rank` | `ridge_rank` |
|---|---:|---:|---:|
| 2x costs | +0.439 | -0.904 | -0.682 |
| Outside v1's 56 coins | +0.514 | -0.009 | +0.167 |
| 2022 | +0.36 | +0.57 | +0.08 |
| 2023 | +1.91 | +0.34 | +0.52 |
| 2024 | +1.69 | +1.08 | +0.68 |
| 2025 (to October) | +1.06 | -1.78 | -1.51 |

## The control
Descriptive only. The fixed formula stays positive in every year, but +1.253 is below the 1.5 gate, DSR(36) is 0.614, and
it is sensitive to costs (+0.439 at 2x). It is not directly comparable with v3's +1.698: the coins, dates and
trading hour all differ, and this run does not separate their effects. The frozen forward test does not change.

## Leak check and amendment
- The frozen `xgb_rank` first **failed** the shuffled-label check (IC -0.02609, SE 0.00328), so nothing was scored.
- Noise-only diagnostics traced it to XGBoost's `topk` pairing, which gave a tilt that did not depend on the labels.
  Amendment 1 switched to `mean` pairing. No real-label model had been fitted.
- The rerun passed: `ridge_rank` +0.00166 (SE 0.00422), `xgb_rank` -0.00014 (SE 0.00148), 10 shuffles each.
- `topk` was never scored on real labels. `mean` recovered less signal on synthetic data, so this result does not show
  that every ranker would fail. The decision rule closes the track anyway.

## Data checks
- 604 coins, 387,603 rows, every listed file downloaded.
- Against v1's 56-coin panel (83,383 rows): close, funding and basis have 0 mismatches. Volume and taker ratio differ on
  57 rows, 51 of them on 2023-08-16.
- All ten daily moves above 5x are continuous trading, not contract changes. Relistings after a halt of more than five
  days are treated as new listings.

## Limits
- Binance has no funding files for the early listings of ICP, TLM and BNX (939 of about 343,000 liquid rows). Those rows
  are not trained on; if held, their funding counts as zero.
- On 2022-02-26 to 2022-02-28 only 87 coins could be scored, against about 133 on the days either side.
- One entry hour (16:00 UTC) and flat costs. Small coins would probably cost more, which would only lower the results.
- 36 trials is a floor: post-hoc cross-venue checks are not counted.

Reproduce: `python -m experiments.crypto_carry_4h_v1.fetch_data`, then `... .run_sweep --shuffle-check`, then
`... .run_sweep`. Tables: `leaderboard.csv`, `robustness.csv`, `paired_test.csv`.
