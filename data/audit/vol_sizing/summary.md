# Volatility sizing test

Cost 0.00115 per unit turnover. Next-bar fills: the weight decided at close t fills at close t+1. Control: constant target through the same simulator and band, average realized weight matched within 0.005. Bootstrap: moving blocks of 21 dates, same dates for every ticker, 2000 replicates, seed 0.

## Selection (NVDA, AMD, MU, bars before 2024-11-21)

| variant | pooled_sharpe_diff | mean_sharpe_var | mean_sharpe_ctl | median_maxdd_var | median_maxdd_ctl | mean_exposure | max_exposure_gap |
|---|---|---|---|---|---|---|---|
| realized|1x median|band 0.05 | 0.0756 | 0.9676 | 0.8920 | -0.5037 | -0.5622 | 0.8735 | 0.0010 |
| ewma|0.8x median|band 0.05 | 0.0676 | 0.9600 | 0.8924 | -0.4727 | -0.4948 | 0.7696 | 0.0007 |
| ewma|1x median|band 0.05 | 0.0604 | 0.9510 | 0.8906 | -0.5009 | -0.5644 | 0.8794 | 0.0010 |
| realized|0.8x median|band 0.05 | 0.0565 | 0.9473 | 0.8908 | -0.4834 | -0.4959 | 0.7680 | 0.0007 |
| realized|1x median|band 0.10 | 0.0501 | 0.9521 | 0.9020 | -0.5012 | -0.5495 | 0.8708 | 0.0043 |
| ewma|0.8x median|band 0.10 | 0.0497 | 0.9600 | 0.9103 | -0.4702 | -0.4960 | 0.7590 | 0.0014 |
| ewma|1x median|band 0.10 | 0.0427 | 0.9412 | 0.8984 | -0.4886 | -0.5495 | 0.8643 | 0.0022 |
| realized|0.8x median|band 0.10 | 0.0414 | 0.9402 | 0.8988 | -0.4762 | -0.5034 | 0.7636 | 0.0050 |
| har|1x median|band 0.10 | 0.0167 | 0.9076 | 0.8909 | -0.5569 | -0.5875 | 0.9379 | 0.0007 |
| har|0.8x median|band 0.10 | 0.0100 | 0.9007 | 0.8907 | -0.4900 | -0.5079 | 0.7898 | 0.0010 |
| har|1x median|band 0.05 | 0.0092 | 0.9032 | 0.8940 | -0.5826 | -0.6148 | 0.9471 | 0.0009 |
| har|0.8x median|band 0.05 | 0.0034 | 0.8962 | 0.8928 | -0.4919 | -0.5256 | 0.7979 | 0.0020 |

**Chosen variant: `realized|1x median|band 0.05`** (highest pooled Sharpe difference vs control).

## Confirmation (chosen variant only, full history)

| ticker | start | end | bars | sharpe_var | sharpe_ctl | sharpe_diff | maxdd_var | maxdd_ctl | exposure_var | exposure_ctl | control_c | trades_var | sharpe_bh | maxdd_bh |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| aapl | 2017-02-03 | 2026-05-01 | 2323 | 1.0545 | 0.9473 | 0.1072 | -0.2809 | -0.3289 | 0.8499 | 0.8494 | 0.8301 | 257 | 0.9381 | -0.3873 |
| amzn | 2017-02-03 | 2026-05-01 | 2323 | 0.8258 | 0.7855 | 0.0402 | -0.4014 | -0.4711 | 0.8030 | 0.8025 | 0.7910 | 268 | 0.7842 | -0.5615 |
| googl | 2017-02-03 | 2026-05-01 | 2323 | 1.0132 | 0.9587 | 0.0545 | -0.3420 | -0.3691 | 0.7992 | 0.7995 | 0.7891 | 290 | 0.9642 | -0.4432 |
| intc | 2017-02-03 | 2026-05-01 | 2323 | 0.3221 | 0.4611 | -0.1391 | -0.6286 | -0.5869 | 0.7160 | 0.7159 | 0.7148 | 340 | 0.4683 | -0.7352 |
| meta | 2017-02-03 | 2026-05-01 | 2323 | 0.5950 | 0.6219 | -0.0269 | -0.5657 | -0.6611 | 0.7768 | 0.7762 | 0.7656 | 273 | 0.6181 | -0.7674 |
| mrvl | 2017-02-03 | 2026-05-01 | 2323 | 0.7865 | 0.7436 | 0.0428 | -0.4143 | -0.5177 | 0.7808 | 0.7806 | 0.7734 | 336 | 0.7520 | -0.6210 |
| msft | 2017-02-03 | 2026-05-01 | 2323 | 0.9415 | 0.8854 | 0.0561 | -0.3137 | -0.3165 | 0.8394 | 0.8390 | 0.8262 | 262 | 0.8762 | -0.3756 |
| riot | 2020-02-05 | 2026-04-02 | 1548 | 0.6831 | 0.8583 | -0.1752 | -0.9383 | -0.9409 | 0.9165 | 0.9174 | 0.9082 | 139 | 0.8608 | -0.9578 |
| tsla | 2017-02-03 | 2026-05-01 | 2323 | 0.7770 | 0.8752 | -0.0982 | -0.6038 | -0.6276 | 0.7829 | 0.7828 | 0.7793 | 342 | 0.8606 | -0.7363 |
| tsm | 2017-02-03 | 2026-05-01 | 2323 | 1.0240 | 0.9802 | 0.0438 | -0.4838 | -0.4802 | 0.7950 | 0.7944 | 0.7891 | 341 | 0.9694 | -0.5714 |

- Pooled Sharpe difference vs control (mean over 10 tickers): **-0.0095**, 95% block-bootstrap interval [-0.1078, +0.0877]
- Median max drawdown: variant -0.4491 vs control -0.4989 (relative reduction +10.0%; needs >= 25% with pooled Sharpe difference >= 0)
- Sharpe criterion (interval above 0): not met. Drawdown criterion: not met.

**Verdict: DROP**

## NVDA/AMD/MU test bars (2024-11-21 on, reported, not decisive)

| ticker | start | end | bars | sharpe_var | sharpe_ctl | sharpe_diff | maxdd_var | maxdd_ctl | exposure_var | exposure_ctl | control_c | trades_var | sharpe_bh | maxdd_bh |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nvda | 2024-11-21 | 2026-08-26 | 440 | 0.7896 | 0.7094 | 0.0802 | -0.2944 | -0.3303 | 0.9013 | 0.9012 | 0.8906 | 45 | 0.7243 | -0.3689 |
| amd | 2024-11-21 | 2026-08-26 | 440 | 1.2630 | 1.4158 | -0.1527 | -0.4482 | -0.3916 | 0.8343 | 0.8351 | 0.8340 | 44 | 1.4185 | -0.4568 |
| mu | 2024-11-21 | 2026-08-26 | 440 | 2.0591 | 2.0839 | -0.0248 | -0.3534 | -0.2849 | 0.6655 | 0.6647 | 0.6650 | 69 | 2.0795 | -0.4083 |

Pooled Sharpe difference -0.0324, interval [-0.2174, +0.1886].

## Env cross-check (chosen variant, $1,000,000, realistic execution, rebalance_band 0)

The env is fed the simulator's held target each bar. Tolerance 0.02 Sharpe. A gap is reported, not fixed.

| ticker | bars | sharpe_sim | sharpe_env | gap | within_tol | maxdd_sim | maxdd_env | exposure_sim | exposure_env | trades_sim | trades_env |
|---|---|---|---|---|---|---|---|---|---|---|---|
| aapl | 2322 | 1.0405 | 1.0313 | -0.0091 | True | -0.2809 | -0.2800 | 0.8499 | 0.8458 | 257 | 2316 |
| amzn | 2322 | 0.8217 | 0.8202 | -0.0015 | True | -0.4014 | -0.4026 | 0.8030 | 0.8011 | 268 | 2315 |
| googl | 2322 | 1.0126 | 1.0117 | -0.0010 | True | -0.3420 | -0.3427 | 0.7992 | 0.7957 | 290 | 2315 |
| intc | 2322 | 0.3159 | 0.3140 | -0.0019 | True | -0.6286 | -0.6338 | 0.7160 | 0.7169 | 340 | 2307 |
| meta | 2322 | 0.5968 | 0.5920 | -0.0048 | True | -0.5657 | -0.5677 | 0.7768 | 0.7730 | 273 | 2312 |
| mrvl | 2322 | 0.7869 | 0.8020 | 0.0152 | True | -0.4143 | -0.4105 | 0.7808 | 0.7792 | 336 | 2309 |
| msft | 2322 | 0.9358 | 0.9375 | 0.0016 | True | -0.3137 | -0.3195 | 0.8394 | 0.8343 | 262 | 2310 |
| riot | 1547 | 0.6792 | 0.6475 | -0.0317 | False | -0.9383 | -0.9452 | 0.9165 | 0.9184 | 139 | 1538 |
| tsla | 2322 | 0.7715 | 0.7661 | -0.0054 | True | -0.6038 | -0.6082 | 0.7829 | 0.7822 | 342 | 2320 |
| tsm | 2322 | 1.0230 | 1.0276 | 0.0046 | True | -0.4838 | -0.4868 | 0.7950 | 0.7934 | 341 | 2307 |

Max |gap| 0.0317; within tolerance on 9 of 10 tickers.