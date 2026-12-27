# Refresh Sweep Drift Comparison (2026-08-07)

## NVDA — `nvda-ppo-minhold1-extended` vs `nvda-ppo-minhold1-extended-refresh-0807`

Baseline seeds matched: 4/4. New seeds matched: 4/4.

| seed | test_sharpe_ratio (base -> new, delta) | test_alpha_vs_qqq (base -> new, delta) | test_actionable_accuracy (base -> new, delta) | test_trade_win_rate (base -> new, delta) | test_trade_rate (base -> new, delta) |
|---|---|---|---|---|---|
| 3 | 0.5366 -> 1.4831 (+0.9465) | -0.3919 -> 0.4973 (+0.8892) | 0.6667 -> 0.5498 (-0.1168) | 0.5882 -> 0.5389 (-0.0493) | 0.0398 -> 0.7643 (+0.7245) |
| 13 | 1.7937 -> 1.5352 (-0.2584) | 0.2050 -> 0.5950 (+0.3899) | 0.5673 -> 0.5498 (-0.0175) | 0.5509 -> 0.5389 (-0.0120) | 0.6206 -> 0.7643 (+0.1437) |
| 7 | 1.7843 -> 1.5084 (-0.2759) | 0.2607 -> 0.5571 (+0.2964) | 0.5673 -> 0.5498 (-0.0175) | 0.5509 -> 0.5389 (-0.0120) | 0.6206 -> 0.7643 (+0.1437) |
| 42 | 1.7197 -> 1.5070 (-0.2127) | 0.3611 -> 0.4968 (+0.1357) | 0.5673 -> 0.5498 (-0.0175) | 0.5509 -> 0.5389 (-0.0120) | 0.6206 -> 0.7643 (+0.1437) |

## AMD — `amd-masked-ppo-v1-low-friction` vs `amd-masked-ppo-v1-low-friction-refresh-0807`

Baseline seeds matched: 1/1. New seeds matched: 1/1.

| seed | test_sharpe_ratio (base -> new, delta) | test_alpha_vs_qqq (base -> new, delta) | test_actionable_accuracy (base -> new, delta) | test_trade_win_rate (base -> new, delta) | test_trade_rate (base -> new, delta) |
|---|---|---|---|---|---|
| 21 | 0.0000 -> 1.3944 (+1.3944) | -0.4192 -> 1.7095 (+2.1287) | 0.0000 -> 0.5284 (+0.5284) | 0.0000 -> 0.5252 (+0.5252) | 0.0000 -> 0.9977 (+0.9977) |

## MU — `mu-phase1-baseline` vs `mu-phase1-baseline-refresh-0807`

Baseline seeds matched: 3/3. New seeds matched: 3/3.

| seed | test_sharpe_ratio (base -> new, delta) | test_alpha_vs_qqq (base -> new, delta) | test_actionable_accuracy (base -> new, delta) | test_trade_win_rate (base -> new, delta) | test_trade_rate (base -> new, delta) |
|---|---|---|---|---|---|
| 3 | 1.7734 -> 0.0000 (-1.7734) | 3.0702 -> -0.4301 (-3.5003) | 0.5495 -> 0.0000 (-0.5495) | 0.5467 -> 0.0000 (-0.5467) | 1.0000 -> 0.0000 (-1.0000) |
| 7 | 1.7172 -> 1.9397 (+0.2225) | 2.6615 -> 5.5227 (+2.8613) | 0.5485 -> 0.5472 (-0.0013) | 0.5457 -> 0.5448 (-0.0008) | 0.9720 -> 0.9954 (+0.0235) |
| 42 | 1.7734 -> 1.9072 (+0.1338) | 3.0702 -> 5.2730 (+2.2028) | 0.5495 -> 0.5470 (-0.0025) | 0.5467 -> 0.5446 (-0.0021) | 1.0000 -> 1.0000 (+0.0000) |

