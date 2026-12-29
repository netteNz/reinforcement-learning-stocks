# Report: `crypto_carry_4h_v1` (4h features, learned rankers, about 600 coins)

**Verdict: CLOSE learned ranking for crypto carry.** The primary trial `xgb_rank` fails 4 of 6 pre-registered gates and
does worse than the fixed formula it was meant to beat. This download contains no holdout data (`>= 2025-11-01`).

Scored on 2026-12-28 from commit `c2dd918`, on CUDA. This is a corrected rerun: the first run wrongly included an index
contract (see "Correction"). Rules: `HYPOTHESIS.md`, including two amendments.

## Result (dev, 5 bp fee + 5 bp spread per side, 1,387 days, 87 to 382 coins a day)

| Trial | Mean IC | Gross Sharpe | Net Sharpe | Max DD | Turnover | DSR(36) |
|---|---:|---:|---:|---:|---:|---:|
| `fixed_carry_taker` (control) | +0.0084 | +2.066 | **+1.253** | -20.9% | 0.370 | 0.614 |
| **`xgb_rank` (primary)** | +0.0808 | +1.140 | **+0.117** | -32.2% | 0.471 | 0.028 |
| `ridge_rank` | +0.0829 | +0.679 | -0.004 | -30.1% | 0.314 | 0.016 |

| Gate (`xgb_rank`) | Needed | Got | |
|---|---|---:|---|
| 1a. Net Sharpe | >= 1.5 | +0.117 | FAIL |
| 1b. Max drawdown | better than -35% | -32.2% | PASS |
| 1c. DSR(36) | >= 0.95 | 0.028 | FAIL |
| 2. Newey-West t vs control (21 lags) | >= 2 | -1.63 | FAIL |
| 3. Net Sharpe outside v1's 56 coins | > 0 | +0.007 | PASS (barely) |
| 4. Net Sharpe at 2x costs | > 0 | -0.906 | FAIL |

## What it means
- **A high IC did not become profit.** Both learned trials have about ten times the control's IC and far lower Sharpe.
  Rank IC ignores the size of moves. Sorted by score, the median next-day return improves steadily from the worst fifth
  of coins to the best, but the average return barely does: best minus worst is +0.4 bp a day for `ridge_rank` (t = 0.07)
  and +3.9 bp for `xgb_rank` (t = 0.75). (Checked 2026-12-29.)
- **Costs take most of what is left, but are not the whole story.** They cut `xgb_rank` from +1.140 gross to +0.117 net.
  Its gross Sharpe is still well below the control's +2.066.
- **Trees did not clearly beat a linear model.** `xgb_rank` minus `ridge_rank`: t = +0.54.
- **"Worse than the control" is suggestive, not proven.** t = -1.63. What fails is the claim that it is better.

## Robustness (information only)

| Net Sharpe | `fixed_carry_taker` | `xgb_rank` | `ridge_rank` |
|---|---:|---:|---:|
| 2x costs | +0.439 | -0.906 | -0.687 |
| Outside v1's 56 coins | +0.517 | +0.007 | +0.173 |
| 2022 | +0.36 | +0.57 | +0.08 |
| 2023 | +1.91 | +0.34 | +0.52 |
| 2024 | +1.69 | +1.08 | +0.68 |
| 2025 (to October) | +1.06 | -1.79 | -1.54 |

## The control
Descriptive only. The fixed formula stays positive in every year, but +1.253 is below the 1.5 gate, DSR(36) is 0.614, and
it is sensitive to costs (+0.439 at 2x). It is not directly comparable with v3's +1.698: the coins, dates and
trading hour all differ, and this run does not separate their effects. The frozen forward test does not change.

## Correction: `ALLUSDT`
Code review found that `ALLUSDT`, Binance's composite index of its USDT perps, had been ranked as a coin. The frozen
rules exclude indices, so it was removed (amendment 2, made after the first scores were seen) and everything was rerun once.
It could have been traded on at most 52 of 1,387 days. The verdict is the same; only gate 3 changed sides, and +0.007 is
effectively zero.

| `xgb_rank` | First run (`9ca9ba5`, 604 symbols) | Corrected (603 coins) |
|---|---:|---:|
| Net Sharpe | +0.119 | +0.117 |
| t vs control | -1.63 | -1.63 |
| Outside v1's 56 coins | -0.009 (FAIL) | +0.007 (PASS) |
| 2x costs | -0.904 | -0.906 |
| Gates failed | 5 of 6 | 4 of 6 |

The control's net Sharpe is +1.253 in both runs.

## Leak check and pairing amendment
- The frozen `xgb_rank` first **failed** the shuffled-label check (IC -0.02609, SE 0.00328), so nothing was scored.
- Noise-only diagnostics traced it to XGBoost's `topk` pairing, which gave a tilt that did not depend on the labels.
  Amendment 1 switched to `mean` pairing. No real-label model had been fitted.
- It then passed before both sweeps. Final panel: `ridge_rank` +0.00166 (SE 0.00421), `xgb_rank` -0.00012 (SE 0.00148),
  10 shuffles each.
- `topk` was never scored on real labels. `mean` recovered less signal on synthetic data, so this result does not show
  that every ranker would fail. The decision rule closes the track anyway.

## Data checks
- 603 coins, 387,516 rows, every listed file downloaded.
- Against v1's 56-coin panel (83,383 rows): close, funding and basis have 0 mismatches. Volume and taker ratio differ on
  57 rows, 51 of them on 2023-08-16.
- All ten daily moves above 5x are continuous trading, not contract changes. Relistings after a halt of more than five
  days are treated as new listings.

## Held coins with no return (added 2026-12-29)
The harness books zero when a held coin has no return that day: 345 coin-days for the control, 388 for `xgb_rank` and 302
for `ridge_rank`. This report first left that out. For the control:
- **125 fall in two Binance archive gaps** (signal dates 2022-02-25 to 02-27 and 03-31 to 04-02). They are not missing
  profit or loss: the return across the gap is already booked on the last day before it.
- **220 follow 62 delistings or long halts.** The position before each one was closed at the last traded price.

| One extra move per delisting | Control net Sharpe (+1.253 as reported) |
|---|---:|
| Every coin falls 50% | +1.183 |
| Every coin rises 50% | +1.329 |
| 10% against the position | +1.174 |
| 25% against the position | +1.064 |

No verdict changes. This stress was not run for the two rankers.

## Limits
- Binance has no funding files for the early listings of ICP, TLM and BNX (939 of about 343,000 liquid rows). Those rows
  are not trained on; if held, their funding counts as zero.
- On 2022-02-26 to 2022-02-28 only 87 coins could be scored, against about 133 on the days either side.
- One entry hour (16:00 UTC) and flat costs. Small coins would probably cost more, which would only lower the results.
- 36 trials is a floor: post-hoc cross-venue checks are not counted.

Reproduce: `python -m experiments.crypto_carry_4h_v1.fetch_data`, then `... .run_sweep --shuffle-check`, then
`... .run_sweep`. Tables: `leaderboard.csv`, `robustness.csv`, `paired_test.csv`.
