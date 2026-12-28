# Experiment Report: `crypto_carry_v3` (Causal `BTC`-Beta Hedge, Local `1d` Prototype)

- **Date:** `2026-12-27`
- **Branch:** `exp/crypto-carry-v3`
- **Data:** reused cached `experiments/crypto_carry_v1/artifacts/panel_1d.parquet` (`2021-01-01` → `2026-11-30`, 56 Binance USD-M perps, 101,158 clean rows)
- **Dev Window:** `2021-01-01` → `2025-10-31` (5 expanding purged walk-forward folds, `1,725` daily OOS periods)
- **Holdout Vault (`>= 2025-11-01`):** **`LOCKED` (untouched)**
- **Verdict:** **`DEV PASSED — STRONGER & CLEANER BETA NEUTRALITY`** — `b30_hedged_t3_vt15` clears **3/3 dev gates** (`Net SR +1.698` vs `v2` anchor `+1.541`, `Max DD -22.3%`, `DSR(6) 0.9920`), slashes realized dev `BTC` beta from **`-0.0340` → `-0.0064`** (`corr -0.1007 → -0.0188`), and stays positive in **5/5 dev years** with only **`+0.032` turnover overhead**.

> **Honest look-ahead note:** `v2`'s holdout (`-0.151` BTC beta in `2026Q3`) motivated testing this overlay, so `v3` keeps `>= 2025-11-01` strictly locked during dev. Even *inside* dev (`< 2025-11-01`), `v2`'s beta had already drifted from `-0.014` (2021) to `-0.143` (2025 Jan–Oct). True untouched out-of-sample validation will be the workstation **`4h` / 100+ pair** run and **Hyperliquid / dYdX v4** paper tracking.

---

## 1. Full 6-Trial Dev Leaderboard (`leaderboard.csv`, `5/5` bps, Holdout Locked)

| # | Trial | Beta Hedge | Tranche | Vol Target | Mean IC | Gross SR | Net SR | Avg Turn | Max DD | Cum Ret (Net) | Kurt | DSR (`N=6`) | Gates (`SR>1.5 / DD>-35% / DSR>0.95`) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `b30_hedged_t3` | `btc_beta_30d` | 3d | None | `+0.0245` | `+2.236` | `+1.725` | `0.502` | `-37.3%` | `+1274.9%` | `12.8` | `0.9942` | `2 / 3` (DD) |
| 2 | `b30_hedged_t3_vt20` | `btc_beta_30d` | 3d | 20% | `+0.0245` | **`+2.294`** | **`+1.721`** | `0.377` | `-29.1%` | `+513.5%` | `19.6` | **`0.9933`** | **3 / 3 PASS** |
| 3 | **`b30_hedged_t3_vt15`** *(apples-to-apples winner)* | `btc_beta_30d` | 3d | **15%** | `+0.0245` | **`+2.264`** | **`+1.698`** | **`0.310`** | **`-22.3%`** | **`+353.2%`** | `31.7` | **`0.9920`** | **3 / 3 PASS** |
| 4 | `b60_hedged_t3_vt15` | `btc_beta_60d` | 3d | 15% | `+0.0245` | `+2.259` | `+1.695` | `0.308` | `-21.5%` | `+348.4%` | `32.5` | `0.9916` | **3 / 3 PASS** |
| 5 | `b60_hedged_t7_vt15` | `btc_beta_60d` | 7d | 15% | `+0.0245` | `+2.001` | `+1.602` | `0.216` | `-22.4%` | `+304.0%` | `34.0` | `0.9872` | **3 / 3 PASS** |
| 6 | `v2_unhedged_t3_vt15` *(exact v2 anchor)* | None | 3d | 15% | `+0.0245` | `+2.050` | `+1.541` | `0.278` | `-21.1%` | `+288.4%` | `26.4` | `0.9817` | **3 / 3 PASS** |

*(Exact third-decimal reproduction check: `v2_unhedged_t3_vt15` = `+1.541`, identical to `crypto_carry_v2` PR #4.)*

---

## 2. Continuous Dev Cost Stress & Realized `BTC` Beta (`n = 1,736`)

| Trial | RT (bps) | Gross SR | Net SR | Max DD | Cum Ret | Turn | **`BTC` Beta** | **`BTC` Corr** | Avg Hedge Wt (`std`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v2_unhedged_t3_vt15` | 10 | `+2.120` | `+1.863` | `-19.2%` | `+417.5%` | `0.277` | `-0.0339` | `-0.1004` | `0.000` (`0.000`) |
| `v2_unhedged_t3_vt15` | 20 | `+2.120` | `+1.605` | `-19.9%` | `+306.9%` | `0.277` | `-0.0340` | `-0.1007` | `0.000` (`0.000`) |
| `v2_unhedged_t3_vt15` | 40 | `+2.120` | `+1.088` | `-23.4%` | `+151.6%` | `0.277` | `-0.0341` | `-0.1011` | `0.000` (`0.000`) |
| **`b30_hedged_t3_vt15`** | 10 | **`+2.325`** | **`+2.039`** | **`-18.5%`** | **`+514.3%`** | `0.309` | **`-0.0063`** | **`-0.0186`** | `+0.067` (`0.120`) |
| **`b30_hedged_t3_vt15`** | 20 | **`+2.325`** | **`+1.753`** | `-21.4%` | **`+369.9%`** | `0.309` | **`-0.0064`** | **`-0.0188`** | `+0.067` (`0.120`) |
| **`b30_hedged_t3_vt15`** | 40 | **`+2.325`** | **`+1.180`** | `-27.0%` | **`+174.9%`** | `0.309` | **`-0.0065`** | **`-0.0193`** | `+0.067` (`0.120`) |
| `b60_hedged_t3_vt15` | 10 | `+2.326` | `+2.041` | `-19.6%` | `+509.8%` | `0.306` | `-0.0164` | `-0.0485` | `+0.057` (`0.111`) |
| `b60_hedged_t3_vt15` | 20 | `+2.326` | `+1.756` | `-20.4%` | `+367.5%` | `0.306` | `-0.0165` | `-0.0489` | `+0.057` (`0.111`) |
| `b60_hedged_t3_vt15` | 40 | `+2.326` | `+1.184` | `-25.6%` | `+174.8%` | `0.306` | `-0.0167` | `-0.0495` | `+0.057` (`0.111`) |

---

## 3. Year-by-Year Stability (`5/5` bps, Dev Only)

| Year | `v2` Net SR / Cum / Beta | **`b30_hedged_t3_vt15` Net SR / Cum / Beta / Avg Hedge** | `b60_hedged_t3_vt15` Net SR / Cum / Beta |
|---|---|---|---|
| 2021 | `+1.81` / `+50.8%` / `-0.014` | `+1.74` / `+47.8%` / `-0.023` / `-0.005` | `+1.65` / `+44.5%` / `-0.037` |
| 2022 | `+1.22` / `+20.6%` / `+0.010` | `+1.08` / `+17.8%` / `+0.017` / `+0.026` | `+1.27` / `+21.3%` / `+0.010` |
| 2023 | `+0.14` / `+1.0%` / `-0.043` | **`+0.12` / `+0.7%` / `+0.014` / `+0.088`** | `-0.01` / `-1.6%` / `-0.005` |
| 2024 | `+2.64` / `+55.8%` / `-0.077` | **`+3.16` / `+70.8%` / `+0.009` / `+0.110`** | `+3.34` / `+76.8%` / `+0.012` |
| 2025 (Jan–Oct) | `+2.27` / `+42.3%` / **`-0.143`** | **`+2.82` / `+56.9%` / `-0.065` / `+0.120`** | `+2.72` / `+53.3%` / `-0.083` |

---

## 4. Next Steps
1. **Commit & PR `exp/crypto-carry-v3`** so the `3990X` + `3090 Ti` / `3080` rig pulls the causal beta-hedge harness.
2. **Workstation scale-out:** expand to **`--interval 4h`** and **100+ USD-M perp pairs** with GPU `rank:pairwise` / `lambdarank`, testing `b30_hedged` on truly unseen `4h` / newer data.
3. **US-venue validation:** replay funding rates, margin rules, and slippage on **Hyperliquid** / **dYdX v4** (Binance Futures is US geo-blocked). `production_ready` remains `false`.

---

## 5. Addendum: Look-Ahead Coin Selection Fix (2026-12-28)

Fixed 2026-12-28: `long_short_bucket_metrics` dropped coins with no next-day return **before ranking** (look-ahead), and booked 0 for a coin still held after losing its score. The BTC hedge now also counts the beta of such coins. Configs are unchanged and the holdout was not touched. The numbers above and `leaderboard.csv` are the original, pre-fix results.

Primary trial `b30_hedged_t3_vt15`, dev only, `5/5` bps:

| Case | Net SR | Max DD | DSR(6) | Gates |
|---|---:|---:|---:|---:|
| Old (pre-fix) | `+1.698` | `-22.3%` | `0.992` | 3/3 |
| Flat (missing = 0) | `+1.677` | `-22.3%` | `0.991` | 3/3 |
| **Best known** | **`+1.689`** | `-22.3%` | `0.992` | **3/3** |
| Stress, -50% | `+1.723` | `-22.3%` | `0.993` | 3/3 |
| Stress, +50% | `+1.592` | `-22.3%` | `0.985` | 3/3 |

- **Best known** is the deciding case, and what the harness now computes by default: real price moves across archive gaps of up to 5 days, price-only returns for ICP (funding missing May 2021 to June 2022), and 0 where a coin's data ends.
- **Stress** assumes a 50% fall or rise wherever a held coin's data ends.
- **Passes in every case.** Counting all 27 v1-v3 carry trials instead of 6, the best-known DSR is `0.951`, so significance is borderline once the full search is counted. (Information only; the gate uses 6.)
- Reproduce: `python scripts/check_missing_return_impact.py --exp crypto_carry_v3` (all trials in `missing_return_check.csv`).

### Vault Boundary Purge Update (2026-12-28)
`evaluate_config` now nulls forward labels on the trailing `1` dev timestamp (`2025-10-31`) whose return used a holdout close (`n_periods: 1,725 -> 1,724`; `leaderboard.csv` untouched). Primary trial `b30_hedged_t3_vt15` dev rescoring: `best_known` **`+1.698` Net SR** (`3/3` gates, `DSR(6) = 0.992`, `DSR(27) = 0.953`), `flat` `+1.685` (`3/3`), `stress_down` `+1.731` (`3/3`), `stress_up` `+1.600` (`3/3`). All purged rows are excluded from `classify_missing` and stress fills (`missing_return_check.csv` refreshed).
