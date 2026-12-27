# Hypothesis: `crypto_carry_v2`

- **Status:** Pre-registered — Stage 2 dev build (`exp/crypto-carry-v2`)
- **Market:** `crypto` (USD-M perpetual futures, reusing cached `panel_1d.parquet` from `crypto_carry_v1`)
- **Branch:** `exp/crypto-carry-v2`
- **Locked OOS Holdout Start:** `2025-11-01` (13 untouched months: `2025-11-01` → `2026-11-30`)

---

## 1. Evidence Carried Forward from `crypto_carry_v1` Dev Audit (`< 2025-11-01`)

- **`carry (-funding_7d_mean)`:** positive IC in **5/5 dev years**, `gross SR = +1.54`, **`beta_BTC = +0.02`** (beta-neutral), worst days were `2022-05-10/11` (`LUNA` death spiral) and `2022-11-08` (`FTT` collapse).
- **`taker_imbalance_7d`:** **`gross SR = +1.17`**, **`beta_BTC = -0.04`**, corr with `funding_7d_mean` = **`-0.14`** (genuinely orthogonal real order flow).
- **Dropped as alpha traps:** `-vol_20d` (`gross SR = -0.72`, `DD = -98.7%`) and `-ret_7d` (`gross SR = -1.48`, `DD = -99.5%`) — high Spearman IC was a right-skew illusion; shorting high-vol/winning alts gets squeezed violently.
- **Verified causal distress guard:** `LUNA-USD` hit `ret_7d = -64.3%` on `2022-05-09` (before `-93.8%` / `-99.3%` collapses), and `FTT-USD` hit `ret_7d = -78.8%` on `2022-11-08` (before `-67.4%` collapse). Blocking `ret_7d < -25%` from the **long bucket only** prevents buying dying tokens whose funding went deeply negative.

## 2. Portfolio Construction Upgrades (Zero ML Overfit)

1. **Inverse-vol bucket weighting (`inverse_vol_col = "raw_vol_20d"`):** raw trailing 20d return std clipped to `[0.01, 0.25]`, normalized to `+1.0` long / `-1.0` short.
2. **Long-leg distress guard (`long_block_col = "long_distress_blocked"`):** exclude `ret_7d < -25%` from long candidates only.
3. **Overlapping `H`-day tranche averaging (`tranche_days = 3` or `7`):** `W_t = (1/H) sum W_raw[t-k]`, evaluated on exact 1d perp total returns and daily L1 turnover (eliminates rebalance-phase luck and cuts churn).
4. **Lagged 15% annualized portfolio vol-target (`target_vol_ann = 0.15`):** scales weights by `min(1.0, target_daily_vol / realized_vol_20d_{t-1})` using strictly past returns (`<= t-1`), capped at `1.0x`.

## 3. Pre-Registered 6-Trial Dev Grid (`5/5` bps Baseline, 5 Purged WF Folds, `top_frac = 0.2`)

1. `carry_invvol_t3`: `-funding_7d_mean`, `tranche_days=3`, inverse-vol
2. `carry_distress_t3`: trial 1 + long-leg distress guard
3. `carry_basis_t3`: `-0.5 * funding_7d_mean - 0.5 * basis_7d_mean`, `tranche_days=3`, inverse-vol + distress guard
4. `carry_taker_t3`: `-0.5 * funding_7d_mean - 0.25 * basis_7d_mean + 0.25 * taker_imbalance_7d`, `tranche_days=3`, inverse-vol + distress guard
5. `carry_taker_t3_vt15`: trial 4 + lagged 15% vol-target
6. `carry_taker_t7_vt15`: trial 5 with `tranche_days=7`

## 4. Pre-Registered Pass Gates (Before Single-Shot `--unlock-holdout`)

- `net_sharpe > 1.5` at baseline `(fee=5, spread=5)` bps
- `max_drawdown > -35%`
- `dsr_multi_trial > 0.95` across all `N = 6` trials
