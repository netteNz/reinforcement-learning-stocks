# Experiment Report: `crypto_carry_v2`

- **Date:** `2026-12-27`
- **Branch:** `exp/crypto-carry-v2`
- **Data:** reused cached `experiments/crypto_carry_v1/artifacts/panel_1d.parquet` (`2021-01-01` → `2026-11-30`, 56 symbols, 101,158 clean rows, 5,740 zombie rows removed)
- **Dev Window:** `2021-01-01` → `2025-10-31` (5 expanding purged walk-forward folds, `1,725` daily OOS periods)
- **Holdout Vault (`>= 2025-11-01`):** **`LOCKED` (untouched)**
- **Stage 2 Verdict:** **`PASS (3 / 3 PRE-REGISTERED GATES)`** — **`carry_taker_t3_vt15`** cleared `net_sharpe > 1.5` (`+1.541`), `max_drawdown > -35%` (`-21.1%`), and `dsr_multi_trial > 0.95` (`0.9817` across `N = 6`). Ready for explicit user approval to run the **single-shot `--unlock-holdout`** test on `2025-11-01` → `2026-11-30`.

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

## 4. Next Step (Pending Explicit Approval)
Run the **single-shot `--unlock-holdout`** validation for `carry_taker_t3_vt15` on `2025-11-01` → `2026-11-30`:
```powershell
.\.venv\Scripts\python.exe scripts\run_experiment.py --exp experiments.crypto_carry_v2.spec --unlock-holdout --merge-shards
```
If holdout confirms positive net Sharpe and matching IC sign, export to `trading-dashboard` Crypto tab (`--export-dashboard data/dashboard_signals`) and scale to `4h` / 100+ coins on your friend's workstation.
