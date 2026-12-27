# Promotion review

Read-only replay of every leaderboard row under each promoted `run_label`. `ensemble_config.json` was not edited.

- **era-old**: the row's own scoring env (old execution path, its execution mode and costs, its balance) on the test split of the first 2849 cache rows, the cache length at training time. Reproduction check against the leaderboard (tolerance 0.01).
- **old**: same env, today's test split.
- **real**: realistic execution, next-bar fills, 10 bp fee + 1 bp spread + 1 bp slippage + $0.05/trade, no market impact, today's test split. *Indicative only*: an old-path model sees shifted inputs (realized weight, cash).
- **long**: share of bars ending with shares held. **trades**: bars with an executed order.
- Buy-and-hold: realistic path, same flat costs, at the same balance.
- Ensembles do not pass action masks (as in `backtest_exit_rules`).

## NVDA: NOT VALIDATED

Label `nvda-ppo-minhold1-extended`, active seeds [3, 13, 7, 42], method `voting`. Feature layout: env auto-detect: 5 market + 8 news + 5 state = 18.
Test split today: 2024-11-21 to 2026-08-26 (440 bars). Training-era test split: 2024-08-16 to 2026-05-01 (428 bars).

| Seed | Row | Active | LB test Sharpe | Era-old Sharpe | Reproduced | Old Sharpe | Old long | Old trades | Old blocked | Real Sharpe | Real return | Real MaxDD | Real long | Real trades |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 7 | 2 | yes | 0.7170 | 0.7170 | yes | 0.7071 | 0.0524 | 14 | 414 | 1.0901 | 0.8565 | -0.2995 | 0.9248 | 39 |
| 3 | 4 | yes | 2.0291 | 2.0291 | yes | 2.0008 | 0.4738 | 102 | 229 | 0.5204 | 0.2432 | -0.3546 | 0.8610 | 75 |
| 42 | 5 | yes | 1.5520 | 1.5520 | yes | 1.5304 | 0.1162 | 28 | 386 | 0.4577 | 0.1884 | -0.2852 | 0.6651 | 209 |
| 3 | 6 | yes | 0.5366 | 0.5366 | yes | 0.5292 | 0.0433 | 12 | 418 | 0.7764 | 0.5108 | -0.3577 | 0.9385 | 33 |
| 7 | 37 | yes | 1.7843 | 1.6768 | NO | 1.6358 | 0.7950 | 179 | 89 | 0.7499 | 0.4572 | -0.2725 | 0.9294 | 47 |
| 13 | 38 | yes | 1.9071 | 1.8369 | NO | 1.8576 | 0.6424 | 146 | 155 | 0.3827 | 0.1357 | -0.3718 | 0.9112 | 59 |
| 13 | 39 | yes | 1.7937 | 1.7224 | NO | 1.6577 | 0.7494 | 175 | 108 | 0.4750 | 0.1970 | -0.3602 | 0.9157 | 47 |
| 21 | 40 | NO | 1.7043 | 1.5359 | NO | 1.4610 | 0.7950 | 79 | 89 | 0.7944 | 0.5379 | -0.3532 | 0.9932 | 3 |
| 21 | 41 | NO | 1.7193 | 1.5468 | NO | 1.4349 | 0.7950 | 120 | 89 | 0.8334 | 0.5788 | -0.3395 | 0.9795 | 11 |
| 42 | 42 | yes | 1.7197 | 1.5959 | NO | 1.5160 | 0.7950 | 172 | 89 | 0.6737 | 0.3807 | -0.3639 | 0.9476 | 31 |

**Old blocked**: bars where a long order was due but no shares were held afterwards (an entry that could not execute, e.g. a `max_weight_delta_per_step` slice worth less than one share on the legacy path, which resets the weight to 0 and so never accumulates).

| Today's test split | Rows | Old Sharpe | Old return | Old MaxDD | Old long | Old trades | Old blocked | Real Sharpe | Real return | Real MaxDD | Real long | Real trades |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ensemble, test-picked | [4, 38, 37, 42] | 1.8576 | 0.6088 | -0.0984 | 0.642 | 146 | 155 | 0.6198 | 0.3277 | -0.3505 | 0.904 | 66 |
| Ensemble, val-picked | [2, 42, 39, 4] | 2.0008 | 0.5404 | -0.0681 | 0.474 | 102 | 229 | 0.8933 | 0.5985 | -0.2648 | 0.902 | 63 |
| Always long, no model | - | 1.4610 | 0.9699 | -0.1972 | 0.795 | 79 | 89 | - | - | - | - | - |
| Buy-and-hold ($1,000) | - | - | - | - | - | - | - | 0.7443 | 0.4965 | -0.3671 | 1.000 | 1 |

Buy-and-hold on the training-era test split: Sharpe 0.7695.

Selection bias (test-picked minus val-picked, old path): -0.1432.
Rows not reproducing the leaderboard: 37, 38, 39, 40, 41, 42.

**Recommendation: NOT VALIDATED**: 229 long orders could not execute on the old path; an always-long agent with no model scores 1.461 there vs 0.744 for real buy-and-hold

Rule: demote when the validation-picked ensemble (old path, today's test split) does not beat buy-and-hold, or is long on more than 95% of bars. A pass counts as NOT VALIDATED if any of its long orders could not execute (rule added after the first review run).

Same rule on the realistic path (indicative, cannot decide alone): KEEP. Agrees with the old path.

**Caveat:** the validation-picked ensemble's old-path run had 229 bars where a long order could not execute, so its old-path result reflects the legacy execution path's blocked entries as well as the model's decisions.

---

## MU: DEMOTE

Label `mu-phase1-baseline`, active seeds [3, 7, 42], method `voting`. Feature layout: _pick_market_cols: 14 market + 0 news + 5 state = 19.
Test split today: 2024-11-21 to 2026-08-26 (440 bars). Training-era test split: 2024-08-16 to 2026-05-01 (428 bars).

| Seed | Row | Active | LB test Sharpe | Era-old Sharpe | Reproduced | Old Sharpe | Old long | Old trades | Old blocked | Real Sharpe | Real return | Real MaxDD | Real long | Real trades |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 7 | 121 | yes | 1.6532 | 1.6694 | NO | 1.8848 | 0.9818 | 183 | 0 | 2.0752 | 7.4742 | -0.3883 | 0.9977 | 3 |
| 3 | 123 | yes | 1.7734 | 1.7592 | NO | 2.1391 | 0.9909 | 170 | 0 | 2.0752 | 7.4742 | -0.3883 | 0.9977 | 3 |
| 42 | 124 | yes | 1.7734 | 1.7592 | NO | 1.9880 | 0.9909 | 127 | 0 | 2.0752 | 7.4742 | -0.3883 | 0.9977 | 3 |
| 7 | 139 | yes | 1.7172 | 1.6256 | NO | 2.0107 | 0.9681 | 169 | 0 | 2.0558 | 6.9108 | -0.4215 | 0.9886 | 7 |
| 3 | 494 | yes | 0.0000 | 0.0000 | yes | 0.0000 | 0.0000 | 0 | 0 | 0.0000 | 0.0000 | -0.0000 | 0.0000 | 0 |
| 42 | 495 | yes | 0.0000 | 0.0000 | yes | 0.0000 | 0.0000 | 0 | 0 | 0.0000 | 0.0000 | -0.0000 | 0.0000 | 0 |

**Old blocked**: bars where a long order was due but no shares were held afterwards (an entry that could not execute, e.g. a `max_weight_delta_per_step` slice worth less than one share on the legacy path, which resets the weight to 0 and so never accumulates).

| Today's test split | Rows | Old Sharpe | Old return | Old MaxDD | Old long | Old trades | Old blocked | Real Sharpe | Real return | Real MaxDD | Real long | Real trades |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ensemble, test-picked | [123, 124, 139] | 1.9880 | 6.2313 | -0.4539 | 0.991 | 127 | 0 | 2.0752 | 7.4742 | -0.3883 | 0.998 | 3 |
| Ensemble, val-picked | [121, 123, 124] | 1.9880 | 6.2313 | -0.4539 | 0.991 | 127 | 0 | 2.0752 | 7.4742 | -0.3883 | 0.998 | 3 |
| Always long, no model | - | 2.0447 | 7.1117 | -0.4056 | 1.000 | 173 | 0 | - | - | - | - | - |
| Buy-and-hold ($1,000) | - | - | - | - | - | - | - | 2.0733 | 7.4719 | -0.3884 | 1.000 | 1 |

Buy-and-hold on the training-era test split: Sharpe 1.7818.

Selection bias (test-picked minus val-picked, old path): +0.0000.
Rows not reproducing the leaderboard: 121, 123, 124, 139.

**Recommendation: DEMOTE**: validation-picked ensemble Sharpe 1.988 does not beat buy-and-hold 2.073; validation-picked ensemble is long on 99.1% of bars (> 95%)

Rule: demote when the validation-picked ensemble (old path, today's test split) does not beat buy-and-hold, or is long on more than 95% of bars. A pass counts as NOT VALIDATED if any of its long orders could not execute (rule added after the first review run).

Same rule on the realistic path (indicative, cannot decide alone): DEMOTE (validation-picked ensemble is long on 99.8% of bars (> 95%)). Agrees with the old path.

---
