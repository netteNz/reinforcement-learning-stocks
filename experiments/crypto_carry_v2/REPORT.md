# Experiment Report: `crypto_carry_v2`

- **Date:** `2026-12-27`
- **Branch:** `exp/crypto-carry-v2`
- **Data:** reused cached `experiments/crypto_carry_v1/artifacts/panel_1d.parquet` (`2021-01-01` → `2026-11-30`, 56 symbols, 101,158 clean rows, 5,740 zombie rows removed)
- **Dev Window:** `2021-01-01` → `2025-10-31` (5 expanding purged walk-forward folds, `1,725` daily OOS periods)
- **Holdout Vault (`>= 2025-11-01`):** **`UNLOCKED` (single-shot `2026-12-27`, zero retuning afterward)**
- **Stage 2 Verdict:** **`HOLDOUT PASSED (WITH BETA CAVEAT)`** — All **6/6 trials** printed **`+1.550` to `+2.227` net Sharpe** on the untouched 394-day holdout (`2025-11-01` → `2026-11-29`, where `BTC` fell `-47.9%`). Pre-selected winner **`carry_taker_t3_vt15`** printed **`holdout_net_sharpe = +1.595`** (`+39.5%` net, `max_dd = -12.2%`, `holdout_IC = +0.0181`), beating its dev Sharpe (`+1.541`). **Caveat:** strategy exhibited mild negative `BTC` beta (`-0.151`, `corr = -0.323`), making `+5%` to `+20%` in all 4 BTC-down quarters and losing `-9.0%` during `2026Q3` (`BTC +39.1%`).

---

## 1. Full 6-Trial Dev Leaderboard (`leaderboard.csv`, `5/5` bps Baseline, Holdout Locked)

| Trial | Composite | Tranche | Distress Guard | Vol Target | Mean IC | IC-IR | Gross SR | Net SR | Avg Turnover | Max DD | Cum Ret (Net) | Skew | Kurtosis | Multi-Trial DSR (N=6) | Gates (SR>1.5 / DD>-35% / DSR>0.95) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`carry_taker_t3_vt15`** | `carry_taker` | 3d | Yes | **15%** | `+0.0245` | `+0.139` | **`+2.050`** | **`+1.541`** | **0.278** | **`-21.1%`** | **`+288.4%`** | `+0.81` | `26.4` | **`0.9817`** | **3 / 3 PASS** |
| `carry_taker_t3` | `carry_taker` | 3d | Yes | None | `+0.0245` | `+0.139` | `+2.065` | `+1.606` | 0.462 | `-37.2%` | `+1079.6%` | `+0.61` | `13.8` | `0.9875` | 2 / 3 (DD `-37.2%`) |
| `carry_taker_t7_vt15` | `carry_taker` | 7d | Yes | 15% | `+0.0245` | `+0.139` | `+1.841` | `+1.474` | 0.198 | `-22.8%` | `+259.3%` | `+1.07` | `27.5` | `0.9759` | 2 / 3 (SR `1.47`) |
| `carry_invvol_t3` | `carry` | 3d | No | None | `+0.0212` | `+0.125` | `+1.791` | `+1.371` | 0.418 | `-54.4%` | `+669.5%` | `+0.59` | `9.2` | `0.9579` | 1 / 3 |
| `carry_basis_t3` | `carry_basis` | 3d | Yes | None | `+0.0254` | `+0.151` | `+1.822` | `+1.308` | 0.495 | `-42.4%` | `+559.0%` | `+0.40` | `10.6` | `0.9414` | 0 / 3 |
| `carry_distress_t3` | `carry` | 3d | Yes | None | `+0.0212` | `+0.125` | `+1.663` | `+1.214` | 0.431 | `-54.1%` | `+456.2%` | `+0.38` | `9.3` | `0.9128` | 0 / 3 |

*Attribution note:*
- Adding orthogonal real taker flow (`+0.25 * taker_imbalance_7d`) lifted `net_sharpe` from `+1.214` (`carry_distress_t3`) to **`+1.606`** (`carry_taker_t3`) and cut DD from `-54.1%` to `-37.2%`.
- Adding lagged 15% annualized vol-targeting (`carry_taker_t3_vt15`, average leverage scale `0.562`) cut DD from `-37.2%` to **`-21.1%`** and turnover from `0.462` to **`0.278`** with only `-0.065` Sharpe cost.

---

## 2. Robustness Diagnostics on `carry_taker_t3_vt15` (Dev Only `< 2025-11-01`)

### Cost Sensitivity (Continuous Dev Series, `n = 1,736`)

| Tier | Fee / Spread (bps) | Round-Trip (bps) | Gross SR | Net SR | Max DD | Avg Turnover | Cum Ret (Net) |
|---|---|---:|---:|---:|---:|---:|---:|
| Maker | `2 / 3` | 10 bps | `+2.12` | **`+1.86`** | `-19.2%` | `0.277` | `+417.5%` |
| Baseline | `5 / 5` | 20 bps | `+2.12` | **`+1.60`** | `-19.9%` | `0.277` | `+306.9%` |
| Stressed | `10 / 10` | 40 bps | `+2.12` | **`+1.09`** | `-23.4%` | `0.277` | `+151.6%` |

*(Slight `+1.60` vs `+1.54` CV difference is the 35-day warm-up period before fold 0 ends.)*

### Year-by-Year Stability (5 / 5 bps — Positive 5 / 5 Years)

| Year | Rank IC | Hit Rate | Gross SR | Net SR | Max DD | Cum Ret (Net) | `n` |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2021 | `+0.0429` | 60.7% | `+2.08` | **`+1.81`** | `-10.3%` | `+50.8%` | 336 |
| 2022 | `+0.0047` | 50.7% | `+2.16` | **`+1.52`** | `-11.8%` | `+28.1%` | 365 |
| 2023 | `+0.0134` | 53.2% | `+0.83` | **`+0.18`** | `-19.2%` | `+1.7%` | 365 |
| 2024 | `+0.0365` | 58.2% | `+2.82` | **`+2.26`** | `-9.9%` | `+54.2%` | 366 |
| 2025 (Jan–Oct) | `+0.0260` | 53.0% | `+2.97` | **`+2.38`** | `-5.9%` | `+47.8%` | 304 |

### Beta & Survivorship Check
- **`BTC` beta:** **`-0.034`** (`corr = -0.101`) — genuinely market-neutral.
- **Average leverage scale:** `0.562` (strictly lagged, capped at `1.0x`).
- **Excluding `LUNA`/`FTT`/`SRM`:** `net_sharpe = +1.69`, `gross_sharpe = +2.20`, `max_dd = -19.9%`, `cum_ret = +353.9%` (edge is not driven by the 3 blowups).

---

## 3. Risks & Honest Caveats
1. **High kurtosis (`26.4`):** even with positive skew (`+0.81`), real perp funding/squeeze tails are fat.
2. **Real-world borrow / short-liquidation / exchange margin:** backtest assumes frictionless cross-margin with `fee+spread` up to 40 bps RT, without liquidation penalties or exchange outages.
3. **Holdout test still required:** `2025-11-01` → `2026-11-30` (13 untouched months) has **not** been inspected yet.

---

## 4. Single-Shot Holdout Vault Results (`2025-11-01` → `2026-11-29`, 394 Unseen Days)

> **Zero retuning after unlock.** All 6 pre-registered trials were evaluated exactly once.

### All 6 Trials on Untouched Holdout (`5 / 5` bps, 20 bp RT)

| Trial | Dev Net SR | **Holdout Net SR** | Holdout IC | Holdout IC-IR | Periods |
|---|---:|---:|---:|---:|---:|
| **`carry_taker_t3_vt15`** *(pre-selected winner)* | `+1.541` | **`+1.595`** | **`+0.0181`** | `+0.106` | 394 |
| `carry_taker_t3` | `+1.606` | `+1.748` | `+0.0181` | `+0.106` | 394 |
| `carry_taker_t7_vt15` | `+1.474` | `+1.550` | `+0.0181` | `+0.106` | 394 |
| `carry_invvol_t3` | `+1.371` | `+2.101` | `+0.0092` | `+0.053` | 394 |
| `carry_basis_t3` | `+1.308` | `+2.140` | `+0.0207` | `+0.129` | 394 |
| `carry_distress_t3` | `+1.214` | `+2.227` | `+0.0092` | `+0.053` | 394 |

### Cost Sensitivity — `carry_taker_t3_vt15` (Holdout)

| Tier | Fee / Spread (bps) | Round-Trip (bps) | Gross SR | Net SR | Max DD | Turnover | Cum Ret (Net) |
|---|---|---:|---:|---:|---:|---:|---:|
| Maker | `2 / 3` | 10 bps | `+2.21` | **`+1.90`** | `-11.4%` | `0.347` | `+49.3%` |
| Baseline | `5 / 5` | 20 bps | `+2.21` | **`+1.59`** | `-12.2%` | `0.347` | `+39.5%` |
| Stressed | `10 / 10` | 40 bps | `+2.21` | **`+0.98`** | `-14.1%` | `0.347` | `+21.7%` |

### Quarter-by-Quarter Breakdown — `carry_taker_t3_vt15` (`5 / 5` bps, `BTC` Holdout `-47.9%`)

| Quarter | Net SR | Cum Ret (Net) | Max DD | `BTC` Return | `n` |
|---|---:|---:|---:|---:|---:|
| `2025Q4` | **`+3.31`** | **`+19.8%`** | `-8.9%` | `-20.0%` | 61 |
| `2026Q1` | **`+1.33`** | **`+5.3%`** | `-5.5%` | `-23.5%` | 90 |
| `2026Q2` | **`+3.29`** | **`+15.6%`** | `-4.0%` | `-12.1%` | 91 |
| `2026Q3` | `-2.13` | `-9.0%` | `-11.6%` | **`+39.1%`** | 92 |
| `2026Q4` | **`+2.01`** | **`+4.9%`** | `-2.6%` | `-30.4%` | 60 |

**Holdout beta caveat:** `BTC` beta shifted from **`-0.034`** (dev) to **`-0.151`** (holdout, `corr = -0.323`, `avg_scale = 0.596`). The strategy shines in bear/chop drawdowns and pulls back during sharp risk-on rallies (`2026Q3`).

---

## 5. Next Stage (`crypto_carry_v3` — Workstation Scaling & Beta Neutrality)
1. **Merge PR #4** into `main` so your friend pulls both the Rich CLI viewer and verified Stage 2 results.
2. **True beta-neutralization (`crypto_carry_v3`):** hedge residual 30d rolling `BTC` beta to `0.00` (eliminates the `-0.15` short-beta drag during rallies like `2026Q3`).
3. **Scale on 3990X + 3090 Ti / 3080:** expand to `--interval 4h` and 100+ USD-M perp pairs with GPU LightGBM/XGBoost ranking loss (`rank:pairwise`) and paper-execution slippage tracking before considering live capital (`production_ready` remains `false`).
4. **Parallel track:** Track 2 (`edgar_diff_v1`) FinBERT + Q4 14B pilot on local RTX 5070 Ti (16 GB `cu128`) or 32B on your friend's 3090 Ti (24 GB).

---

## 6. Addendum: Look-Ahead Coin Selection Fix (2026-12-28)

Fixed 2026-12-28: `long_short_bucket_metrics` dropped coins with no next-day return **before ranking** (look-ahead), and booked 0 for a coin still held after losing its score. Configs are unchanged and the holdout was not touched. The numbers above and `leaderboard.csv` are the original, pre-fix results.

Primary trial `carry_taker_t3_vt15`, dev only, `5/5` bps:

| Case | Net SR | Max DD | DSR(6) | Gates |
|---|---:|---:|---:|---:|
| Old (pre-fix) | `+1.541` | `-21.1%` | `0.982` | 3/3 |
| Flat (missing = 0) | `+1.526` | `-21.1%` | `0.980` | 3/3 |
| **Best known** | **`+1.536`** | `-21.1%` | `0.981` | **3/3** |
| Stress, -50% | `+1.569` | `-21.1%` | `0.984` | 3/3 |
| Stress, +50% | `+1.456` | `-21.1%` | `0.971` | **2/3 (SR)** |

- **Best known** is the deciding case, and what the harness now computes by default: real price moves across archive gaps of up to 5 days, price-only returns for ICP (funding missing May 2021 to June 2022), and 0 where a coin's data ends.
- **Stress** assumes a 50% fall or rise wherever a held coin's data ends.
- **Fragile:** passes on the best-known data, but its margin over the `1.5` gate is too thin to survive the +50% stress.
- Reproduce: `python scripts/check_missing_return_impact.py --exp crypto_carry_v2` (all trials in `missing_return_check.csv`).

### Vault Boundary Purge Update (2026-12-28)
`evaluate_config` now nulls forward labels on the trailing `1` dev timestamp (`2025-10-31`) whose return used a holdout close (`n_periods: 1,725 -> 1,724`; `leaderboard.csv` untouched). Primary trial `carry_taker_t3_vt15` dev rescoring: `best_known` **`+1.543` Net SR** (`3/3` gates, `DSR(6) = 0.982`), `flat` `+1.533` (`3/3`), `stress_down` `+1.575` (`3/3`), **`stress_up` `+1.463` (`2/3` — fails the `1.5` Sharpe gate)**. All purged rows are excluded from `classify_missing` and stress fills (`missing_return_check.csv` refreshed).
