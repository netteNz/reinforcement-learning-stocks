# Report: `okx_carry_oracle_v1` (zero-lag OKX signal oracle on Hyperliquid)

**Verdict: FAIL (`1/3` pre-registered gates). Closed 2026-12-30; keep the frozen `hl_elig_30d_1m_v2` forward paper test unchanged.** OKX `0d` `carry` recovered `+0.526` Sharpe over `1d`-delayed Binance Vision `carry_taker` on identical HL-eligible coin-days and cut `19 bp` max drawdown from `-26.8%` to `-18.3%`, but over `884` dev days the gain is not statistically separable (`NW-t = +0.95 < 1.50`, `DSR(38) = 0.4659`) and `2023` was negative (`-0.579`).

Rules were pre-registered in `HYPOTHESIS.md` before fetching real data. Holdout prices (`>= 2025-11-01`) were never used; `2025-11-01` funding settlements included in the `2025-10` monthly archive were purged post-review (see Post-Run Corrections).

## 1. Walk-Forward Dev Leaderboard (`leaderboard.csv`, `10 bp` RT, `n_splits=4`)

| Trial | Mean IC | IC-IR | Gross SR | Net SR | Avg Turn | Max DD | Cum Ret | DSR(1) | DSR(2) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`okx_carry_b30_t3_vt15`** | `+0.0264` | `+0.095` | `+1.651` | **`+1.363`** | `0.297` | `-17.2%` | `+77.4%` | `0.9794` | `0.9358` |
| `okx_carry_basis_b30_t3_vt15` | `+0.0183` | `+0.066` | `+1.292` | `+0.946` | `0.346` | `-16.7%` | `+45.6%` | `0.9242` | `0.8197` |

`876` OOS dev days (`2025-10-31` purged via `label_horizon_bars=1`), `0` missing forward returns on held coins.

## 2. Matched 3-Way HL-Eligible Comparison (`36` Coins, `19,967` Coin-Days, `885` Dev Days)

| Cost | Signal | Variant | Mean IC | Net SR | Max DD | Cum Ret | BTC Beta | DSR(38) | NW-t vs BN 1d |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `10bp` | **`okx`** | **`carry`** | **`+0.0252`** | **`+1.385`** | **`-17.2%`** | **`+79.6%`** | `-0.016` | `0.4659` | **`+0.95`** |
| `10bp` | `okx` | `carry_basis` | `+0.0165` | `+0.947` | `-16.7%` | `+45.6%` | `-0.020` | `0.2340` | `+0.05` |
| `10bp` | `binance` | `carry_taker` | `+0.0329` | `+1.291` | `-18.0%` | `+70.3%` | `-0.013` | `0.4458` | `+1.23` |
| `10bp` | `binance` | `carry` | `+0.0357` | `+0.823` | `-26.5%` | `+39.1%` | `-0.000` | `0.1792` | `-0.07` |
| `10bp` | `binance` | `carry_basis` | `+0.0324` | `+0.762` | `-23.1%` | `+35.2%` | `-0.004` | `0.1591` | `-0.26` |
| `10bp` | `binance_delay_1d` | `carry_taker` | `+0.0273` | `+0.859` | `-25.3%` | `+41.7%` | `-0.025` | `0.2007` | `-` |
| `10bp` | `binance_delay_1d` | `carry_basis` | `+0.0245` | `+0.361` | `-29.3%` | `+12.8%` | `-0.021` | `0.0536` | `-1.38` |
| `10bp` | `hyperliquid` | `carry` | `-0.0032` | `-0.284` | `-30.6%` | `-14.4%` | `-0.025` | `0.0045` | `-1.76` |
| `10bp` | `hyperliquid` | `carry_basis` | `-0.0016` | `-0.553` | `-36.9%` | `-23.4%` | `-0.026` | `0.0012` | `-2.02` |
| `19bp` | **`okx`** | **`carry`** | **`+0.0252`** | **`+1.126`** | **`-18.3%`** | **`+59.8%`** | `-0.016` | `0.3220` | **`+0.94`** |
| `19bp` | `okx` | `carry_basis` | `+0.0165` | `+0.633` | `-17.8%` | `+26.9%` | `-0.021` | `0.1157` | `-0.02` |
| `19bp` | `binance` | `carry_taker` | `+0.0329` | `+1.035` | `-19.4%` | `+52.0%` | `-0.013` | `0.2938` | `+1.25` |
| `19bp` | `binance_delay_1d` | `carry_taker` | `+0.0273` | `+0.604` | `-26.8%` | `+26.1%` | `-0.025` | `0.1088` | `-` |
| `19bp` | `hyperliquid` | `carry` | `-0.0032` | `-0.547` | `-37.3%` | `-23.4%` | `-0.025` | `0.0013` | `-1.73` |

`binance_delay_1d` has `884` days; paired Newey-West `t` (`21` lags) aligns series on `exec_timestamp = signal_timestamp + delay_days`.

## 3. Operational Universe Summary (Each Oracle's Own HL-Eligible Coverage)

| Cost | Signal | Variant | Coins | Coin-Days | Net SR | Max DD | Cum Ret | NW-t vs BN 1d |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `10bp` | `okx` | `carry` | `36` | `19,967` | `+1.385` | `-17.2%` | `+79.6%` | `+0.74` |
| `10bp` | `binance` | `carry_taker` | `41` | `22,604` | `+1.284` | `-14.4%` | `+66.4%` | `+1.17` |
| `10bp` | `binance_delay_1d` | `carry_taker` | `41` | `22,604` | `+0.951` | `-24.2%` | `+46.5%` | `-` |
| `19bp` | `okx` | `carry` | `36` | `19,967` | `+1.126` | `-18.3%` | `+59.8%` | `+0.72` |
| `19bp` | `binance` | `carry_taker` | `41` | `22,604` | `+1.029` | `-15.9%` | `+49.3%` | `+1.20` |
| `19bp` | `binance_delay_1d` | `carry_taker` | `41` | `22,604` | `+0.701` | `-26.0%` | `+31.1%` | `-` |

## 4. Cross-Venue Correlations & Yearly Breakdown (Matched, `10 bp` RT)

| Score Pair (`N = 19,967`) | Pearson | Spearman |
|---|---:|---:|
| `okx vs bn (carry)` | `+0.5524` | `+0.5581` |
| `okx vs bn (carry_basis)` | `+0.5252` | `+0.5012` |
| `okx carry_basis vs bn carry_taker` | `+0.5009` | `+0.4851` |
| `hl vs bn (carry)` | `+0.4197` | `+0.4260` |
| `okx vs hl (carry)` | `+0.3465` | `+0.3474` |

| Year | `okx carry` Net SR (Cum / DD) | `okx carry_basis` Net SR | `bn_d1 carry_taker` Net SR | `bn_d1 carry_basis` Net SR |
|---|---:|---:|---:|---:|
| `2023` (`216d` / `215d`) | `-0.579` (`-9.2%` / `-17.2%`) | `-0.469` | `-1.020` | `-1.507` |
| `2024` (`366d`) | **`+1.920`** (`+38.8%` / `-8.8%`) | `+2.321` | `+1.432` | `+1.296` |
| `2025 (Jan-Oct)` (`303d`) | **`+2.774`** (`+42.5%` / `-6.3%`) | `+0.542` | `+1.969` | `+0.918` |

## 5. Pre-Registered Gates (`gates.csv`, Matched 3-Way)

| Variant | Gate 1 (`NW-t >= 1.50` & beat BN 1d) | Gate 2 (`DD 19bp > -20%`) | Gate 3 (`IC >= 0.015` & 3/3 yrs > 0) | Overall | `DSR(38)` 10bp |
|---|---|---|---|---|---:|
| `carry` | **FAIL** (`NW-t +0.95`) | **PASS** (`-18.3%`) | **FAIL** (`2023 -0.579`) | **FAIL** | `0.4659` |
| `carry_basis` | **FAIL** (`NW-t +0.05`) | **PASS** (`-17.8%`) | **FAIL** (`2023 -0.469`) | **FAIL** | `0.2340` |

## What It Means
- **The economic latency story holds directionally:** institutional funding (`OKX` `+1.385`, `BN` `+1.291`) works where Hyperliquid-native funding fails (`-0.284`, `IC -0.0032`). `okx carry` beat `1d`-delayed Binance Vision `carry_taker` in all three calendar years (`+0.44` to `+0.81` SR higher each year) and at both cost tiers (`+0.526` SR @ `10bp`, `+0.523` SR @ `19bp`).
- **Historical dev breadth/duration cannot prove the gap:** over `884` days with fat tails (matched `okx carry` kurtosis `16.0`, `leaderboard.csv` `15.76`), `SE(delta SR) ~ 0.55`, so even un-delayed `0d` Binance `carry_taker` vs `1d`-delayed Binance `carry_taker` only hits `NW-t = +1.23`. Across `38` cumulative carry trials, `DSR(38) = 0.4659` falls well short of significance.
- **No goalpost-moving:** closing offshore real-time REST oracle search leaves `hl_elig_30d_1m_v2` unchanged; only forward paper calendar time (`scripts/run_daily_carry.py`, measuring real `executable - model` delay cost) adds new out-of-sample degrees of freedom.

## Data & Alignment Checks
- Stage 0 `--probe` (US IP, zero blocks): `market/history-candles (bar=1Dutc)`, `history-mark-price-candles`, `history-index-candles`, `public/funding-rate-history`, and `market-data-history?module=3` (`2024-06` ZIP) all returned `OK`.
- `bar=1Dutc` `BTC-USDT-SWAP` daily return lag-0 correlation (`N = 39`, `2024-06`): **`+0.9999` vs Binance**, **`+0.9990` vs Hyperliquid** (`±1d` lags `-0.16..-0.18`).
- In the calm `2024-06` probe window (`N = 32`), BTC `funding_1d` vs BN showed `-0.517` (`MAE 1.86 bps/d`) because Binance BTC funding sat near its flat `+1 bp / 8h` interest-rate clamp while OKX moved sub-bp around it. Across all `19,967` matched coin-days, `okx vs bn (carry)` Spearman correlation is **`+0.5581`**.
- Stage 1 full fetch (`2023-03-01..2025-10-31`): **`43/56` symbols** (`40,944` rows), **`100.0%` basis**, **`100.0%` funding** (`99.9%` on `TIA-USD`), **`100.0%` forward funding**, all from `mdh_monthly`. `13` symbols skipped cleanly (`EOS`, `FTM`, `FTT`, `LUNA2`, `MATIC`, `MKR`, `OCEAN`, `OMG`, `RNDR`, `SEI`, `SRM`, `VET`, `WAVES`).

## Post-Run Corrections
1. **`op_bn` Hyperliquid-eligibility mask (`compare_oracles.py`):** Initial run merged `CryptoCarryV3Spec` scores onto `hl_panel` without masking by Hyperliquid's `$1M` 30d ADV / 30-bar rule (reproducing the un-gated `fixed` `+2.157` figure from `hyperliquid_carry_v1`). Added `mask_bn_to_hl_eligibility` (plus duplicate-index-safe sorting and unit tests) and re-scored locally: `Operational Universe` `binance carry_taker` is `+1.284` `0d` / `+0.951` `1d`-delayed @ `10bp` (vs `cross_venue_check.csv` `+1.285` / `+0.949`, which used an `inner` merge that dropped `22` HL symbols). **Matched 3-Way and `gates.csv` were already HL-eligible and did not change.**
2. **Boundary holdout funding purge & delayed Rank IC (adversarial review fixes):**
   - `fetch_data.py` now clamps `after_ms` to `end_ts + 1h`, filters `mark_df`/`index_df` to `[start_ts, end_ts]`, clamps `_fetch_funding_history_api` to `< HOLDOUT_START`, drops settlements `>= HOLDOUT_START` before aggregation, asserts `2025-10-31` `fwd_funding_1d` is all-`NaN`, uses per-month locks without caching transient failures, checks missing days for Tiers 2-3 while keeping realized tiers ahead of Tier 4, guards JSON/archive parsing, and fails closed on per-symbol errors unless `--allow-partial`. All `43` `2025-10-31` `fwd_funding_1d` rows were purged from the cached local parquet (they were never read by `merge_okx_onto_hl` or any metric).
   - `compare_oracles.py` now shifts `fwd_return` by `-delay_days` before computing Rank IC for `binance_delay_1d` (`matched carry_taker`: `+0.0329 -> +0.0273`, `carry_basis`: `+0.0324 -> +0.0245`). No gate or verdict changed.

Reproduce:
```powershell
.\.venv\Scripts\python.exe -m experiments.okx_carry_oracle_v1.fetch_data --probe
.\.venv\Scripts\python.exe -m experiments.okx_carry_oracle_v1.fetch_data
.\.venv\Scripts\python.exe scripts\run_experiment.py --exp okx_carry_oracle_v1 --merge-shards
.\.venv\Scripts\python.exe -m experiments.okx_carry_oracle_v1.compare_oracles
```
