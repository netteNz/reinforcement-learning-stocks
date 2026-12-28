# Hypothesis: `hyperliquid_carry_v1` (US-Venue Transfer Test)

- **Date:** `2026-12-27`
- **Branch:** `exp/hyperliquid-carry-v1` (branched off `exp/crypto-carry-v3` PR #7)
- **Venue:** Hyperliquid USD-M Perpetuals — historical hourly funding & `premium` from Hugging Face [`ironflow/hyperliquid-funding`](https://huggingface.co/datasets/ironflow/hyperliquid-funding) (CC-BY-NC-4.0, collected directly from Hyperliquid `fundingHistory`, bit-for-bit verified against live `/info`, `2023-05`–`2026-07` 90d embargo) paired with live `POST https://api.hyperliquid.xyz/info` `candleSnapshot` (`1d` OHLCV, US-accessible, no geo-block). Live REST pagination stays available for Phase 2 trailing daily snapshots (`--funding-source rest`).
- **Universe:** All overlapping Binance `UNIVERSE_56` coins (44 total, including 5 delisted symbols for anti-survivorship) + top liquid Hyperliquid-native perps by `dayNtlVlm` up to `65` coins (`BTC` always included).
- **Eligibility Filter:** `min_avg_quote_vol_30d >= $1,000,000` (vs `$5M` on Binance to accommodate Hyperliquid's early-2024 volume ramp) and `min_prior_bars >= 30`.
- **Holdout Vault:** **`>= 2025-11-01` strictly LOCKED** (aligned with `crypto_carry_v2` / `crypto_carry_v3`).

## Hypothesis
If the cross-sectional funding-carry + causal `BTC`-beta hedge edge documented in `crypto_carry_v3` (`Net SR +1.698`, `DD -22.3%`, `BTC beta -0.0064` on Binance Vision `1d`) reflects real perp leverage crowding rather than a Binance-specific quirk, replaying the **frozen** `T3 / VT15 / btc_beta_30d (cap 0.75) / inverse-vol / distress-guard` specification on Hyperliquid hourly-aggregated daily data should remain strongly profitable after fees and stay beta-neutral.

## Feature Parity Disclosure
Hyperliquid's public API provides:
- hourly `fundingRate` (aggregated causally to `funding_1d` and post-entry `fwd_funding_1d` with the exact same midnight boundary as Binance)
- hourly `premium` (last value per UTC day -> `basis_close`)
- daily OHLCV (`quote_volume = volume * close`)

It does **not** expose historical `taker_buy_quote_volume`. Therefore we test the exact frozen `carry` and `carry_basis` variants from `crypto_carry_v2` (zero re-tuning of weights, windows, thresholds, or portfolio mechanics) with and without `btc_beta_30d` hedging under realistic Hyperliquid fee tiers (`10 bp RT` base maker/mid-taker and `19 bp RT` conservative taker stress).

## Pre-Registered Gate 1 Pass Criteria
1. **Net Sharpe > `1.00`** on Hyperliquid dev (`< 2025-11-01`, `10 bp RT` base cost).
2. **`|Realized BTC beta| < 0.05`** on the `b30_hedged` portfolio.
3. **Cross-venue `funding_1d` correlation vs Binance `> 0.75`** on overlapping pairs & dates.
