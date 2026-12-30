# Hypothesis: `okx_carry_oracle_v1` (Zero-Lag Keyless Institutional Signal Oracle)

## Motivation
In `hyperliquid_carry_v1`, `data.binance.vision`'s 8-11h S3 archive lag degrades cross-venue
Hyperliquid execution on matched coin-days from `+1.285` Net SR (`0d`) to `+0.949` Net SR
(`1d`-delayed) at `10 bp` RT, and worsens `19 bp` RT Max Drawdown from `-14.4%` to `-26.0%`.

This experiment tests whether **OKX (`USDT-SWAP`)** - whose `00:00 UTC` candles (`bar=1Dutc`),
mark/index basis, and realized funding endpoints are keyless and US-IP accessible - recovers the
zero-lag cross-sectional carry edge on Hyperliquid-eligible coin-days with **zero formula tuning**.

## Pre-Registered Specification
- **Universe:** `UNIVERSE_56` from `experiments/crypto_carry_v1/fetch_data.py`, mapped to OKX
  perpetual contracts `{BASE}-USDT-SWAP` (index `{BASE}-USDT`). Unlisted contracts (`51001`) are
  skipped cleanly; missing funding stays `NaN`.
- **Execution venue:** Hyperliquid (`experiments/hyperliquid_carry_v1/artifacts/panel_1d.parquet`),
  with OKX supplying strictly causal signal columns only (`okx_quote_volume`, `okx_funding_1d`,
  `okx_basis_close`).
- **Warmup & Dev Window:** OKX warmup from `2023-03-01`; dev window `< 2025-11-01` (`2023-05-01`
  through `2025-10-30`). Trailing dev bar `2025-10-31` is purged (`label_horizon_bars=1`) because
  its 1d forward exit touches `2025-11-01`.
- **Holdout Vault:** Strictly locked at `holdout_start = "2025-11-01"`. `fetch_data.py` defaults to
  `--start 2023-03-01 --end 2025-10-31` and refuses `--end >= 2025-11-01` without
  `--allow-holdout-download`.
- **Joint Eligibility (causal, per UTC day):**
  - HL: `hl_bar_num >= 30` and trailing 30d avg `hl_quote_volume >= $1,000,000`
  - OKX: `okx_bar_num >= 30`, trailing 30d avg `okx_quote_volume >= $1,000,000`, and finite `okx_funding_1d`
- **Causal Features & Rank Normalization:** 7d rolling means (`min_periods=3`) of `okx_funding_1d`
  and `okx_basis_close` (`(mark_close - index_close) / index_close`), cross-sectionally
  rank-normalized to `[-1, 1]` across jointly eligible coins at each UTC timestamp.
- **Frozen Portfolio Overlay (`v3` defaults, zero re-tuning):**
  - `tranche_days = 3`, `rebalance_step = 1`, `top_frac = 0.20`
  - `inverse_vol_col = "raw_vol_20d"`
  - `long_block_col = "long_distress_blocked"` (`ret_7d < -25%` excluded from longs)
  - `target_vol_ann = 0.15` (strictly lagged, capped at `1.0x`)
  - `beta_col = "btc_beta_30d"`, `beta_hedge_symbol = "BTC-USD"`, `beta_hedge_cap = 0.75`
- **Cost Tiers:**
  - `10 bp` RT (`fee_bps=2.5`, `spread_bps=2.5`)
  - `19 bp` RT (`fee_bps=4.5`, `spread_bps=5.0`)

## Pre-Registered Trials (2) & Cumulative Trial Counter
- Prior crypto carry trials: `36` (`v1`: 15, `v2`: 6, `v3`: 6, `hl_v1`: 6, `4h_v1`: 3).
- New OKX frozen trials: `2` -> `N_TRIALS_TOTAL = 38` for global `DSR(38)`.
  1. `okx_carry_b30_t3_vt15`: `score = -okx_funding_7d_mean`
  2. `okx_carry_basis_b30_t3_vt15`: `score = -0.5 * okx_funding_7d_mean - 0.5 * okx_basis_7d_mean`

## Pre-Registered Pass/Fail Gates (Dev Only, Matched 3-Way HL-Eligible Coin-Days)
1. **Gate 1 (Delay Recovery @ 10 bp & 19 bp):**
   - `Net SR @ 10 bp > bn_delay_1d(carry_taker) Net SR @ 10 bp`
   - AND `Net SR @ 19 bp > bn_delay_1d(carry_taker) Net SR @ 19 bp`
   - AND execution-date-aligned paired `newey_west_t(r_okx_0d - r_bn_delay_1d, lags=21) >= +1.50`
     (strict `>= +2.00` and `DSR(38)` also reported alongside).
2. **Gate 2 (Drawdown Tail Fix):**
   - `Max Drawdown @ 19 bp > -0.20` (strictly better than `-20.0%`).
3. **Gate 3 (Signal Validity & Stability):**
   - `Mean IC(okx_score -> hl_fwd_return) >= +0.015`
   - AND `Net SR @ 10 bp > 0.0` in all 3 dev calendar years (`2023`, `2024`, `2025 Jan-Oct`).

Execution-date alignment maps each portfolio return row to
`exec_timestamp = signal_timestamp + delay_days` before differencing so shared market shocks
cancel cleanly in the paired Newey-West test.
