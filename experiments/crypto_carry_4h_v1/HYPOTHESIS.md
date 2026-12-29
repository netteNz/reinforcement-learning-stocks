# Hypothesis: `crypto_carry_4h_v1`

- **Status:** Pre-registered. Frozen before any score is computed on real data. Amended before scoring, and its exclusion list corrected after scoring (section 10).
- **Market:** `crypto` (Binance USD-M perpetual futures)
- **Data:** `data.binance.vision` monthly 4h klines, funding and premium index, `2021-01` to `2025-10`
- **Locked holdout start:** `2025-11-01`. This download contains no holdout data.

## 1. Question

Does a learned cross-sectional ranker using 4h data beat the fixed carry formula, at prices that could be traded?

One decision is made per day. Binance's futures API is geo-blocked here and the public files arrive 8 to 11 hours after the close, so a 4h-rebalanced result could not be earned.

Prior evidence is against it: `crypto_carry_v1` tried a daily XGBoost regressor on 56 coins and all three trials lost money. New here: a ranking objective, 4h features, about 10x the coins, and the smoothing and risk rules from v2 and v3.

## 2. Universe

- Every symbol in the archive listing ending in `USDT` (no `_`) with a kline file in the period, dead ones included.
- Dated delivery contracts (`BTCUSDT_210326`) and settled old listings (`...USDTSETTLED`, `ICPUSDT_SETTLED`) do not qualify.
- `excluded_symbols.csv` removes stablecoins, indices and tokenized metals. Exclusion depends on what the contract is, never on performance.
- Eligibility, point in time: at least 30 daily rows and a 30-day mean daily quote volume of at least $5M.

## 3. Data rules

- Every listed zip must download and parse, or nothing is built. Zips are checked by CRC.
- A month listed for klines but not for funding or premium is recorded in the manifest.
- Zero-volume (zombie) bars are dropped.
- A coin with no traded bar for more than 5 days restarts as a new listing (`BNX-USD.2`) with no history, so it must earn the 30-day eligibility again. Binance reuses tickers after redenominations and token swaps. Found in price data, before any score was computed.
- After the full download, `check_parity.py` lists every daily close that moved more than 5x either way. These are reviewed before scoring, and only on what the contract is.
- One row per coin per UTC day `D`, timestamp `D 00:00`. A day needs at least 1 traded 4h bar.
- Features use bars with `open_time` in `[D, D+1)`. `funding_1d` sums settlements (time rounded to the hour) in `[D 00:00, D 23:59]`.

## 4. Execution and labels

The price at time `T` is the close of the 4h bar ending at `T`.

- Entry `T1 = D+1 16:00`, exit `T2 = D+2 16:00` UTC.
- `fwd_return = P(T2)/P(T1) - 1 - sum(funding with T1 < settlement <= T2)`.
- `fwd_return` is missing if either price is missing, or a settlement is missing from the window. A settlement is missing when the gap between two records exceeds both of their own `funding_interval_hours`.
- `realized_return` (portfolio scoring only): equals `fwd_return` where that exists. Otherwise, with entry at `T1` required, exit at the first 4h close at or after `T2` within 5 days, else the last close after `T1`, less known funding. Missing if the window runs past the end of the data.
- Training targets and rank IC use `fwd_return` only.

## 5. Portfolio (identical for all trials)

- Top and bottom 20%, 3-day overlapping tranches, inverse 20-day vol weights.
- Distress guard: no long if the 7-day return is below -25%.
- 30-day BTC beta hedge, capped at 0.75.
- 15% annualized vol target, capped at 1.0x, using returns up to `t-2` (`vol_target_lag = 1`: with a 16:00 exit, yesterday's return is not known at decision time).
- Costs: 5 bp fee + 5 bp spread per side.
- A scored day on which BTC lacks a score, vol or beta stops the run.

## 6. Validation

- `label_horizon_bars = 2`, `purge_bars = 3`, `embargo_bars = 2`.
- The first 365 days are train only, then 5 expanding walk-forward folds.

## 7. Trials (three, no tuning)

| Trial | Score |
|---|---|
| `fixed_carry_taker` (control) | `-0.5*funding_7d - 0.25*basis_7d + 0.25*taker_7d` on ranks |
| `ridge_rank` | ridge (`l2 = 10`, no intercept) on the features; target is the per-day return rank centered to `[-1, 1]` |
| **`xgb_rank`** (primary) | XGBoost `rank:pairwise` on per-day return quintiles 0-4 |

**Features (24), each ranked across eligible coins per day to `[-1, 1]`, missing = 0.** Both learned trials see identical inputs.

- 13 from v1: `funding_1d`, `funding_7d_mean`, `funding_30d_zscore`, `basis_close`, `basis_7d_mean`, `taker_buy_ratio`, `taker_imbalance_7d`, `ret_1d`, `ret_7d`, `ret_30d`, `vol_20d`, `vol_scaled_mom_30d`, `log_quote_vol_30d`
- 11 from 4h data, all as of `D+1 00:00`:

| Feature | Definition |
|---|---|
| `ret_4h_last`, `ret_12h_last` | return of the last 4h / 12h |
| `funding_last` | latest settlement rate on day `D` |
| `basis_chg_24h` | premium close change over 24h |
| `taker_ratio_last_4h`, `taker_ratio_last_12h` | taker buy share of quote volume |
| `vol_7d_4h` | std of 4h returns over 42 bars |
| `vol_ratio_7d_30d` | 42-bar std / 180-bar std |
| `downside_vol_7d_4h` | root mean square of negative 4h returns over 42 bars |
| `volume_surge` | day `D` quote volume / trailing 30-day mean (including `D`) |
| `max_4h_ret_7d` | largest 4h return in 42 bars |

Rolling windows need half their bars.

**XGBoost:** `tree_method hist`, `device cuda` (no CPU fallback), `max_depth 3`, 300 rounds, `eta 0.05`, `subsample 0.8`, `colsample_bytree 0.8`, `min_child_weight 50`, `reg_lambda 10`, `lambdarank_pair_method mean`, `lambdarank_num_pair_per_sample 1` (amendment 1), seeds 1-5. Each seed's predictions are percentile-ranked within the day, then averaged. Ranking group = day; days with fewer than 10 labelled eligible coins are left out of training.

Fewer than 50 usable training rows stops the run.

## 8. Decision rule

DSR counts **36 trials**: 27 (v1-v3) + 6 (Hyperliquid) + these 3. Post-hoc cross-venue checks are not counted, so 36 is a floor.

`xgb_rank` passes only if all hold:

1. Net Sharpe >= 1.5 (1a), max drawdown better than -35% (1b), DSR(36) >= 0.95 (1c).
2. Daily net return minus the control's: Newey-West t (21 lags) >= 2.
3. Net Sharpe > 0 on coins outside v1's 56. The same model scores are restricted to those coins; BTC is kept only as the hedge: its score is set to the day's median, it is barred from the long bucket, and the run stops if it is ever picked.
4. Net Sharpe > 0 at 2x costs (10 bp fee + 10 bp spread).

| Result | Next step |
|---|---|
| Pass | Propose a Hyperliquid check and a separate shadow paper log. No holdout unlock without separate approval |
| Fail | Close learned ranking for crypto carry. No retuning, no extra seeds or features |
| Fail, control does well | Report it as descriptive only. The frozen forward test does not change |

`ridge_rank` and the per-year tables are information only.

**Leak check (run before scoring):** `--shuffle-check` permutes labels within each day in training, 10 times with different seeds. For both learned trials the mean rank IC must lie within 3 standard errors of zero. A single shuffle can miss zero without a leak, because a noise-trained model still tilts at random towards real features.

The v2 holdout has already been used once, so even a pass is weaker evidence than a fresh test. The forward paper test remains the only source of new data.

## 9. Out of scope

Real orders, wallets or keys, holdout unlocks, forward-test changes, scheduled jobs, dashboard export.

## 10. Amendments

**Amendment 1 (2026-12-28, before any real-label model was fitted or scored).** `xgb_rank` pairing changed from `topk` with 20 pairs to `mean` with 1 pair per sample. Nothing else changed: same gates, features, other parameters, seeds and 36-trial count.

- **Trigger:** the leak check failed for `xgb_rank` (mean rank IC -0.02609, SE 0.00328, 10 shuffles). `ridge_rank` passed (+0.00166, SE 0.00422).
- **Diagnostic:** models trained on noise labels only (6 repeats, 2 seeds), scored by rank IC on the development folds:

| Noise labels | `topk` | `mean` |
|---|---:|---:|
| Shuffled within day | -0.0183 (SE 0.0052) | +0.0023 (SE 0.0012) |
| Same shuffles, flipped (`4 - label`) | -0.0307 (SE 0.0077) | -0.0019 (SE 0.0011) |
| Purely random | -0.0237 (SE 0.0070) | not run |

- **Cause:** not a leak, since purely random labels give the same negative IC. `topk` builds pairs only around the currently top-scored coins, so flipping the labels does not flip the score. The noise-trained score leaned towards coins with extreme feature values (correlation 0.58 to 0.71 with the mean absolute feature). `mean` treats both ends alike.
- **Limits:** this is a change after the freeze. The diagnostic compared noise-trained models with development-period returns, though no strategy result was seen. On synthetic data `mean` recovered less of the signal than `topk` (0.32 vs 0.75 correlation), so the ranker may be weaker.
- **Stop rule:** the leak check must pass on both learned trials before scoring. If `xgb_rank` fails it again, 4A closes without a third pairing setting.

**Amendment 2 (2026-12-28, after scoring).** `ALLUSDT` added to `excluded_symbols.csv`. This applies the section 2 rule, which already removes indices; it does not change the rule.

- **Trigger:** code review of PR #15. `ALLUSDT` is Binance's composite index of its USDT-quoted perps, launched 2025-08-06. Its daily return correlates 0.994 with the median coin's.
- **Affected:** 52 days on which it could be traded, 2025-09-04 to 2025-10-25, in all three trials.
- **Already seen:** the first run, from commit `9ca9ba5` (results in `7fb3708`), failed 5 of 6 gates with `xgb_rank` net Sharpe +0.119 and the control at +1.253.
- **Unchanged:** gates, features, model settings, seeds, costs and the 36-trial count. All 604 symbols were checked again and no other index, stablecoin or metal was found.
- **Rule:** the leak check and sweep are rerun once on 603 coins. The corrected result is final whichever way it goes, and the report shows both.
