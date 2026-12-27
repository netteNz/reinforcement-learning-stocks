# Experiment Report: `crypto_carry_v1`

- **Date:** `2026-12-26`
- **Branch:** `exp/crypto-carry-v1`
- **Data:** `data.binance.vision` USD-M perpetual futures (`2021-01-01` → `2026-11-30`, **56 symbols**, **101,158 valid rows**, **5,740 zombie rows dropped**, `100%` funding coverage, `99.6–99.9%` basis coverage)
- **Dev Window:** `2021-01-01` → `2025-10-31` (5 expanding purged walk-forward folds)
- **Holdout Vault (`>= 2025-11-01`):** **`LOCKED` (untouched)**
- **Stage 1 Verdict:** **`PROMISING / MARGINAL PASS`** — Zero-parameter `carry_baseline (h=3)` cleared `mean_ic > 0.02` (`+0.0370`), cleared `net_sharpe > 1.0` (`+1.417` at 5+5 bps), hit `dsr_single_trial = 0.9994`, and landed just shy of the `0.95` multi-trial DSR gate (`dsr_multi_trial = 0.9264` across 15 trials). **Holdout remains locked.**

---

## 1. Full 15-Trial Dev Leaderboard (`leaderboard.csv`, Holdout Locked)

| Model | Horizon (`h`) | Fee/Spread (bps) | Mean IC | IC-IR | Hit Rate (IC>0) | Gross Sharpe | Net Sharpe | Avg Turnover | Max DD | Cum Ret (Net) | `n_periods` | Single DSR | Multi-Trial DSR (N=15) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`carry_baseline`** | **3d** | **5 / 5** | **`+0.0370`** | **`+0.223`** | **59.2%** | **`+1.734`** | **`+1.417`** | **1.10** | **`-61.0%`** | **`+999.0%`** | **573** | **`0.9994`** | **`0.9264`** |
| `carry_baseline` | 1d | 5 / 5 | `+0.0212` | `+0.125` | 54.5% | `+1.436` | `+0.993` | 0.53 | `-77.3%` | `+393.0%` | 1725 | `0.9860` | `0.6653` |
| `ridge (l2=10)` | 3d | 2 / 3 | `-0.0247` | `-0.129` | 43.5% | `+1.165` | `+0.906` | 1.65 | `-41.3%` | `+184.3%` | 458 | `0.9650` | `0.5167` |
| `ridge (l2=10)` | 3d | 5 / 5 | `-0.0247` | `-0.129` | 43.5% | `+1.165` | `+0.647` | 1.65 | `-46.3%` | `+94.9%` | 458 | `0.9007` | `0.3137` |
| `carry_baseline` | 7d | 5 / 5 | `+0.0523` | `+0.318` | 62.7% | `+0.811` | `+0.610` | 1.87 | `-76.3%` | `+126.6%` | 243 | `0.9025` | `0.3175` |
| `ridge (l2=10)` | 7d | 2 / 3 | `-0.0110` | `-0.060` | 47.1% | `+0.622` | `+0.481` | 2.00 | `-42.4%` | `+51.9%` | 194 | `0.8335` | `0.2112` |
| `ridge (l2=10)` | 1d | 2 / 3 | `-0.0322` | `-0.168` | 43.2% | `+1.242` | `+0.434` | 1.80 | `-49.4%` | `+43.0%` | 1380 | `0.8024` | `0.1787` |
| `ridge (l2=10)` | 7d | 5 / 5 | `-0.0110` | `-0.060` | 47.1% | `+0.622` | `+0.340` | 2.00 | `-48.2%` | `+25.2%` | 194 | `0.7504` | `0.1368` |
| `ridge (l2=10)` | 3d | 10 / 10 | `-0.0247` | `-0.129` | 43.5% | `+1.165` | `+0.130` | 1.65 | `-55.1%` | `-8.4%` | 458 | `0.6003` | `0.0647` |
| `ridge (l2=10)` | 7d | 10 / 10 | `-0.0110` | `-0.060` | 47.1% | `+0.622` | `+0.057` | 2.00 | `-59.4%` | `-15.1%` | 194 | `0.5441` | `0.0485` |
| `xgboost` | 7d | 5 / 5 | `+0.0008` | `+0.005` | 49.5% | `+0.291` | `-0.076` | 2.60 | `-44.1%` | `-29.9%` | 194 | `0.4421` | `0.0277` |
| `xgboost` | 3d | 5 / 5 | `-0.0002` | `-0.001` | 50.7% | `+0.417` | `-0.374` | 2.51 | `-58.7%` | `-55.9%` | 458 | `0.2403` | `0.0066` |
| `ridge (l2=10)` | 1d | 5 / 5 | `-0.0322` | `-0.168` | 43.2% | `+1.242` | `-0.374` | 1.80 | `-77.7%` | `-58.8%` | 1380 | `0.2354` | `0.0064` |
| `ridge (l2=10)` | 1d | 10 / 10 | `-0.0322` | `-0.168` | 43.2% | `+1.242` | `-1.988` | 1.80 | `-96.7%` | `-96.6%` | 1380 | `0.0001` | `< 0.0001` |
| `xgboost` | 1d | 5 / 5 | `+0.0016` | `+0.010` | 51.3% | `+0.567` | `-2.002` | 2.63 | `-95.5%` | `-95.4%` | 1380 | `< 0.0001` | `< 0.0001` |

*Note on fold 0:* `ridge` and `xgboost` skipped fold 0 because `elig_tr = 37 < 50` (the 30-day liquidity warm-up leaves only 1 valid day before fold 0 ends), giving `458` 3d periods vs `573` for zero-param `carry_baseline`.

---

## 2. Dev-Only Diagnostics (`carry_baseline`, `h = 3d`, `< 2025-11-01`)

### Year-by-Year Stability (IC Positive 5 / 5 Years)

| Year | Rank IC | Hit Rate | Total Net Sharpe (5/5 bps) | Max DD | Price-Only Net Sharpe | Funding-Only Cum Ret |
|---|---:|---:|---:|---:|---:|---:|
| 2021 | `+0.0540` | 65.2% | `+3.38` | `-22.3%` | `+2.79` | `+47.6%` |
| 2022 | `+0.0110` | 50.1% | `+0.50` | `-24.7%` | `-0.53` | `+47.4%` |
| 2023 | `+0.0112` | 50.7% | `-0.70` | `-44.9%` | `-1.30` | `+22.8%` |
| 2024 | `+0.0663` | 69.4% | `+1.81` | `-27.9%` | `+1.24` | `+19.4%` |
| 2025 (Jan–Oct) | `+0.0472` | 61.9% | `+1.31` | `-23.4%` | `+0.91` | `+11.7%` |

### Key Structural Findings
1. **Funding carry is real, persistent, and compressing over time:** The funding-only leg (zero price movement) returned **`+258.3%`** cumulative (`gross SR = +7.02`), positive every year, while compressing from `~+47%/yr` (2021–2022) → `~+20%/yr` (2023–2024) → `~+14%/yr` annualized (2025).
2. **Not a `LUNA`/`FTT`/`SRM` artifact:** Excluding all three blowups slightly **improved** the signal (`IC +0.0369 → +0.0389`, net SR `+1.60 → +1.67` on the continuous dev series, max DD `-45.7%`).
3. **Long vs. short legs:** Long-only low-funding (`net SR = +0.76`, `DD = -85.6%`) and short-only high-funding (`net SR = +0.05`, `DD = -86.9%`) both carry massive crypto beta drawdowns; market-neutral L/S cuts DD roughly in half (`-45.7%` to `-61.0%` depending on 3-day rebalance phase!).
4. **Rebalance-phase sensitivity:** Entering the 3-day cycle on different days shifts `net_sharpe` from `+1.42` (`DD -61.0%`, `runner.py` anchor `2021-02-04`) to `+1.60` (`DD -45.7%`, anchor `2021-01-31`). Production/v2 should average overlapping 3-day tranches (`1/3` rebalanced daily) to eliminate timing luck.

### Univariate Feature Rank ICs (`h = 3d`, Dev Only `< 2025-11-01`)

| Feature | Rank IC | Hit Rate (IC>0) | IC-IR (per bar) | Interpretation |
|---|---:|---:|---:|---|
| **`vol_20d`** | **`-0.0742`** | 38.5% | **`-0.268`** | Strong low-volatility anomaly (high-vol alts decay) |
| **`funding_1d`** | **`-0.0394`** | 40.0% | **`-0.234`** | Realized carry + crowding reversal |
| **`funding_7d_mean`** | **`-0.0372`** | 40.8% | **`-0.225`** | Smoother carry baseline (used in `carry_baseline`) |
| **`basis_7d_mean`** | **`-0.0366`** | 40.6% | **`-0.231`** | Spot-perp premium confirms crowding |
| **`ret_7d`** | **`-0.0341`** | 43.2% | **`-0.152`** | Weekly cross-sectional reversal |
| **`taker_imbalance_7d`** | **`+0.0209`** | 53.9% | **`+0.115`** | Sustained real taker buy pressure continues |
| `ret_1d` | `-0.0209` | 46.1% | `-0.096` | Short-term reversal |
| `vol_scaled_mom_30d` | `-0.0162` | 45.9% | `-0.077` | Weak |
| `funding_30d_zscore` | `-0.0145` | 46.2% | `-0.085` | Weak |
| `log_quote_vol_30d` | `+0.0137` | 51.6% | `+0.063` | Mild large-cap tilt |
| `ret_30d` | `-0.0086` | 47.6% | `-0.036` | Near-zero / noise |
| `taker_buy_ratio` | `+0.0076` | 51.6% | `+0.044` | Noisy at 1d |
| `basis_close` | `-0.0333` | 42.7% | `-0.201` | Spot-perp basis |

### Why Raw Ridge & XGBoost Failed
On the latest dev fold, Ridge fitted to raw clipped returns assigned its **largest positive weights** to `ret_30d` (`+0.0036`, univariate IC `-0.0086`) and `vol_20d` (`+0.0018`, univariate IC **`-0.0742`**) because OLS on fat-tailed altcoin pumps chases rare right-tail outliers instead of cross-sectional ranks. Both Ridge and XGBoost also suffered `1.65–2.63×` turnover vs `0.53–1.10×` for `carry_baseline`.

---

## 3. Data Integrity Summary (`panel_1d_manifest.json`)

- **56/56 symbols** fetched (`2021-01-01` → `2026-11-30`), **101,158 clean daily rows**.
- **`5,740` zero-volume zombie rows dropped automatically**, notably:
  - `FTTUSDT`: 1,477 dropped (valid end `2022-11-14`)
  - `WAVESUSDT`: 902 dropped (valid end `2024-06-11`)
  - `OCEANUSDT`: 888 dropped (valid end `2024-06-25`)
  - `FTMUSDT`: 693 dropped (valid end `2025-01-06`)
  - `OMGUSDT`: 668 dropped (valid end `2025-01-31`)
  - `SRMUSDT`: 560 dropped (valid end `2022-11-15`)
  - `MKRUSDT`: 448 dropped (valid end `2025-09-08`)
  - `ICPUSDT`: 82, `RNDRUSDT`: 14, `MATICUSDT`: 7, `LUNAUSDT`: 1 (valid end `2022-05-12`)

---

## 4. Recommended Next Step (`crypto_carry_v2` — Still Before Unlocking Holdout!)

1. **Do NOT unlock `>= 2025-11-01` yet** for `v1` Ridge/XGBoost (they failed dev). Keep the 13-month vault untouched for one clean final test.
2. **Design `crypto_carry_v2` (tiny 3–5 trial grid, high DSR power):**
   - Replace raw-return OLS with **cross-sectional rank target** (or simple fixed-weight signed composite of the 4 economically distinct factors: `-funding_7d_mean`, `-basis_7d_mean`, `-vol_20d`, `-ret_7d`, `+taker_imbalance_7d`).
   - Add **tranche averaging** (3 overlapping 3-day sleeves, 1/3 rebalanced daily) to eliminate rebalance-phase noise and cut turnover.
   - Add **inverse-volatility weighting** to attack the `-46%` to `-61%` max drawdown.
   - Scale on the workstation (`3990X` + `3090 Ti` / `3080`) to **`--interval 4h`** and **100+ coins** with LightGBM/XGBoost ranking loss (`rank:pairwise` / `lambdarank`).
3. **Optionally:** if you want to visually inspect `carry_baseline (h=3)` signals in `trading-dashboard` Crypto tab right now, run with `--export-dashboard data/dashboard_signals` (`production_ready` stays `false`).
