# Phase 4A: `crypto_carry_4h_v1` (4h data, GPU ranker, broad coin universe)

## Context
4A was queued as "4h bars plus a GPU XGBoost ranker on 100+ coins". The carry rule in the forward test is a fixed formula on daily data. 4A asks: **does a learned ranker using 4h data beat that formula, at prices you could actually trade?**

**Change from the original idea: 4h data, but one decision a day.** Trading every 4 hours on Binance signals can't be done from here:
- Binance's futures API returned HTTP 451 (geo-blocked) when I tested it on 2026-12-28.
- The public files come once a day. The last three arrived 8.2, 8.6 and 11.3 hours after the close.

A 4h-rebalanced backtest would show a Sharpe nobody here could earn. Instead, 4h bars supply richer features and let us price the trade at a realistic hour.

**Prior evidence is against it:** `crypto_carry_v1` already tried a daily XGBoost regressor on 56 coins, and all three trials lost money (net Sharpe -0.076 to -2.002, turnover 2.5-2.6). What's new here: a ranking objective, 4h features, about 10x the coins, and the smoothing and risk rules added in v2 and v3.

## Design (frozen in `HYPOTHESIS.md` before any score is computed)

| Item | Choice |
|---|---|
| Data | Binance Vision 4h klines, funding, premium; 2021-01 to **2025-10 only**, so this download contains no holdout data |
| Coins | All USDT perps listed in that period (611 before exclusions), dead ones included. Exclude stablecoin, index and non-crypto perps through a committed list |
| Eligibility | Existing point-in-time rule: 30 days of history and at least $5M average daily volume |
| Signal | Row D uses data through D+1 00:00 UTC |
| Trade | Enter at **D+1 16:00 UTC**, exit at D+2 16:00 UTC. This is later than your roughly 12:30 UTC run, so slightly conservative |
| Funding | Settlements in (D+1 16:00, D+2 16:00] |
| Portfolio | Same as the forward test's rule: top/bottom 20%, 3-day tranches, inverse vol, distress guard, 30d BTC beta hedge, 15% vol target |
| Costs | 5 bp fee + 5 bp spread per side; stress at 2x |
| Validation | First 365 days train only, then 5 expanding folds, purge 3 days |

**Three trials, no tuning:**

| Trial | Score | Purpose |
|---|---|---|
| `fixed_carry_taker` | The current formula | Control, on the same coins and prices |
| `ridge_rank` | Linear model on ranked features and ranked returns | Shows whether trees add anything |
| **`xgb_rank`** (primary) | `rank:pairwise` on daily return quintiles; depth 3, 300 trees, rate 0.05, average of 5 fixed seeds | The hypothesis |

Features are about 24 cross-sectional ranks: the 13 existing daily ones, plus 4h ones such as last 4h/12h return, latest funding, 24h basis change, recent taker flow, 7d vol from 4h bars, downside vol, volume surge and largest 4h move.

## Decision rule
DSR counts **36 trials**: 27 (v1-v3) + 6 (Hyperliquid) + these 3. The post-hoc cross-venue checks aren't counted, so 36 is a floor.

`xgb_rank` **passes only if all hold:**
1. Net Sharpe >= 1.5, max drawdown better than -35%, DSR(36) >= 0.95.
2. It beats the control: paired daily net-return difference has Newey-West t >= 2.
3. Net Sharpe > 0 on **coins outside the original 56**. These are the least-searched data we have, though they share the same dates.
4. Net Sharpe > 0 at 2x costs.

| Result | Next step |
|---|---|
| Pass | Propose a Hyperliquid check and a separate shadow paper log. No holdout unlock without your separate approval |
| Fail | Close learned ranking for crypto carry. No retuning, no extra seeds or features |
| Fail, but control does well | Report it as descriptive only. The frozen forward test does not change |

The v2 holdout has already been used once, so even a pass is weaker evidence than a fresh test. The forward paper test remains the only source of new data.

## Build
Branch `feature/crypto-carry-4h-v1` from fresh `main`. Copy this plan to `.claude/plans/crypto-carry-4h-v1.md`. One Sonnet subagent builds it; I review the diff and run the checks.

**New, in `experiments/crypto_carry_4h_v1/`**
- `fetch_data.py`: lists Binance's archive first, then requires every listed file to download. Any failure stops the run, with nothing silently treated as missing. Caches each file, resumes after Ctrl-C, and shows a Rich bar with ETA. Leaves the v1 daily fetcher unchanged.
- `panel.py`: turns 4h bars into **one row per coin per day**, so the shared harness can stay on `interval="1d"` and its daily vol limits, gap rule and annualization remain correct.
- `spec.py`: features and the three trials. Reuses `_rank_zscore_by_timestamp`, `attach_causal_risk_columns`, `attach_causal_btc_betas` and the v2 composite.
- `run_sweep.py`: scores trials, coin-subset check, cost stress, paired test and per-year table; frees GPU memory in a `finally` and prints memory before and after. Declares `merge_script`, as `edgar_diff_v2` does.
- `HYPOTHESIS.md`, `excluded_symbols.csv`, then `REPORT.md` and CSV results.

**Small changes to `src/research/` (defaults keep every existing result identical)**
- `min_train_periods` on `ExperimentConfig`. It is fixed at 30 days today, and v1's models had to skip their first fold because of that.
- `vol_target_lag`, default 0. With a 16:00 exit, yesterday's return isn't known when the book is computed around 12:30, so 4A uses a lag of 1.

**Details to get right (confirmed in the code)**
- Set `label_horizon_bars=2` explicitly. The default of 1 would leave row 10-30, which exits on 2025-11-01, inside the locked holdout.
- Write new 4h parsers. The v1 ones round to the day and keep only one bar; they also treat timeouts as "file missing".
- Supply `realized_return` for delistings and gaps, using 4h prices. The harness otherwise books a missing return as zero.
- Stop if BTC lacks a score, volatility or beta on an eligible scoring day. The harness would silently skip the hedge.
- Carry the date as a group column for the ranker, and keep it out of the features.
- Compute DSR(36) in `run_sweep.py`, following `edgar_diff_v2/run_sweep.py`. The shared merge can only count the rows it merges.
- Pass `vol_target_lag` through all three calls in `runner.py`. Other scripts keep the default.

**Tests:** hand-calculated entry, exit and funding boundaries; changing data after D+1 00:00 leaves row D's features unchanged; no label reaches 2025-11-01; ranking groups line up with dates; missing file stops the run; lag and defaults behave; same seed gives the same scores.

## Verification
1. **Data parity:** daily bars rebuilt from 4h must match the existing 56-coin panel before 2025-11-01; list any differences.
2. **Harness parity:** v3 `b30_hedged_t3_vt15` still gives +1.698 after the `src/research/` changes.
3. **Leak check:** shuffled labels must give a rank IC near zero.
4. Smoke run on synthetic data, then a timing check on a few coins and one fold before giving you the full commands.
5. Full test suite, in parallel parts. PR, `pr-review-loop`, and **no merge without your go**. Copilot's quota is exhausted, so expect to need `/code-review` again.

## Commands you'll run (after the build)
From the repo root:
```powershell
.\.venv\Scripts\python.exe -m experiments.crypto_carry_4h_v1.fetch_data
.\.venv\Scripts\python.exe -m experiments.crypto_carry_4h_v1.run_sweep
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
```

| Stage | Estimate | Basis |
|---|---:|---|
| Download | about 30-40 min, once | Up to 42,000 small files; a 36-file sample ran at 22 per second |
| Sweep | about 2-5 min | 25 GPU fits at about 1.4 s each (measured on synthetic data of similar size); the rest is feature building and scoring, not yet timed |

You paste the output back, and I analyze it and write the report.

## Out of scope
Real orders, wallets or keys, holdout unlocks, forward-test changes, scheduled jobs, dashboard export.
