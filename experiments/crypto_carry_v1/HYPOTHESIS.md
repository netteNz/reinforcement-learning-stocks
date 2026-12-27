# Hypothesis: `crypto_carry_v1`

- **Status:** Pre-registered (Track 1 — awaiting `spec.py` + historical ingestion)
- **Market:** `crypto`
- **Branch:** `exp/crypto-carry-v1`
- **Locked OOS Holdout Start:** `2025-07-01` (never touched until final single-shot validation)

## 1. Hypothesis & Economic Mechanism
Perpetual futures funding rates represent structural carry paid by leveraged directional traders. Combining **funding carry / spot-perp basis** with **cross-sectional residual momentum and vol-scaled reversal** across the top 50–100 liquid coins should produce a positive net-of-fee cross-sectional ranking edge.

## 2. Dataset & Survivorship Check
- **Bars:** 4h or 1d spot + perp OHLCV (`BTC-USD`, `ETH-USD`, `SOL-USD`, ...) + 8h realized funding rates.
- **Universe rule (anti-survivorship):** rank coins by **trailing 30-day dollar volume** at each rebalance timestamp; include delisted pairs where available.
- **Symbol format for dashboard export:** Yahoo-style `<BASE>-USD` (matches `trading-dashboard` Crypto tab and `_RL_SYMBOL_RE`).
- **Cache path:** `experiments/crypto_carry_v1/artifacts/` (gitignored).

## 3. Realistic Cost & Impact Assumptions
- Taker fee + spread grid: `fee_bps` in `{5, 10}`, `spread_bps` in `{5, 10}` (stress-test maker vs taker).
- Capacity / impact check: `src/market_impact.py` (Almgren-Chriss) for smaller-cap coins.
- Rebalance cadence: `8h` or `1d` (avoid over-trading funding flips).

## 4. Hardware Split (Workstation)
- **256 GB RAM:** hold full multi-asset panel + lag/rolling matrix in memory.
- **RTX 3090 Ti (`--gpu 0`) / RTX 3080 (`--gpu 1`):** GPU LightGBM / XGBoost shards via `scripts/run_experiment.py --worker-id`.
- **Threadripper 3990X:** parallel fee/turnover stress tests and purged walk-forward / CPCV splits.

## 5. Stage 1 Pass Criteria (Pre-Registered)
- Mean cross-sectional Rank IC > `0.02` (`ic_ir` > `0.5` annualized equivalent)
- Net-of-cost Sharpe > `1.0` vs BTC and equal-weight universe benchmarks
- Multi-trial Deflated Sharpe Ratio (`dsr_multi_trial`) > `0.95`
- Single-shot `--unlock-holdout` confirms positive net Sharpe and IC sign

## 6. Dashboard Integration
Export the winning config's OOS signals with:
```bash
python scripts/run_experiment.py --exp experiments.crypto_carry_v1.spec --export-dashboard data/dashboard_signals
```
(`production_ready` remains `false` until holdout validation passes PR review.)
