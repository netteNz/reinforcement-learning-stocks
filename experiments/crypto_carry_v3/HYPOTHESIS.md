# Hypothesis: `crypto_carry_v3` (Causal `BTC`-Beta Hedge Overlay)

- **Status:** Pre-registered — Local `1d` prototype (`exp/crypto-carry-v3`)
- **Market:** `crypto` (reuses cached `experiments/crypto_carry_v1/artifacts/panel_1d.parquet`, 56 Binance USD-M perps)
- **Branch:** `exp/crypto-carry-v3`
- **Holdout Vault (`>= 2025-11-01`):** **`LOCKED`** (never unlocked during `v3` dev sweep)

> **Honest look-ahead / snooping disclosure:** `crypto_carry_v2`'s single-shot holdout (`+1.595` net Sharpe vs `BTC -47.9%`) revealed that realized `BTC` beta drifted from `-0.034` (dev) to **`-0.151`** (holdout, losing `-9.0%` in the `2026Q3` `BTC +39.1%` rally). Because `v2`'s holdout informed this remediation, `v3` keeps holdout strictly locked during dev and treats the **workstation `4h` / 100+ pair expansion** and **US-venue (Hyperliquid / dYdX v4) paper tracking** as the true untouched out-of-sample test.

## 1. Causal `BTC`-Beta Hedge Overlay
- Compute strictly causal rolling `beta_i(t) = cov(r_i, r_BTC) / var(r_BTC)` over window `W in {30, 60}` days (`min_periods=15`), clipped to `[0.0, 2.5]` (warm-up `NaN` filled with `1.0`, `BTC-USD` forced to `1.0`).
- At each rebalance timestamp `t`, compute ex-ante tranche portfolio beta:
  `port_beta = sum_i w_i * beta_i(t)`
- Overlay `-clip(port_beta, -beta_hedge_cap, +beta_hedge_cap)` on `BTC-USD` (`beta_hedge_cap = 0.75`) **before** lagged portfolio vol-targeting, L1 turnover, and funding/price P&L accounting.
- Zero look-ahead; full hedge trading cost and BTC perp funding are charged accurately.

## 2. Pre-Registered 6-Trial Dev Grid (`5/5` bps Baseline, 5 Purged WF Folds)
1. `v2_unhedged_t3_vt15` — exact `v2` anchor (`beta_col=None`, `tranche_days=3`, `target_vol_ann=0.15`)
2. `b30_hedged_t3_vt15` — 30d BTC-beta hedge, `tranche_days=3`, `target_vol_ann=0.15`
3. `b60_hedged_t3_vt15` — 60d BTC-beta hedge, `tranche_days=3`, `target_vol_ann=0.15`
4. `b30_hedged_t3` — 30d BTC-beta hedge, `tranche_days=3`, unscaled
5. `b60_hedged_t7_vt15` — 60d BTC-beta hedge, `tranche_days=7`, `target_vol_ann=0.15`
6. `b30_hedged_t3_vt20` — 30d BTC-beta hedge, `tranche_days=3`, `target_vol_ann=0.20`

## 3. Success Criteria (Dev Comparison vs `v2` Anchor)
- Maintain `net_sharpe > 1.50` and `max_drawdown > -35%` and `dsr_multi_trial > 0.95`
- Keep realized dev `|BTC beta| <= 0.05` (with lower ex-ante beta drift across regimes)
- Verify hedge turnover overhead stays small (`delta turnover <= 0.08`)
