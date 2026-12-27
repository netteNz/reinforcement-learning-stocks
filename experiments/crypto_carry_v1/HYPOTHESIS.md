# Hypothesis: `crypto_carry_v1`

- **Status:** Pre-registered — Stage 1 dev build (`exp/crypto-carry-v1`)
- **Market:** `crypto` (USD-M perpetual futures)
- **Branch:** `exp/crypto-carry-v1`
- **Data Source:** `data.binance.vision` static monthly ZIP archives (keyless, US-reachable, live through `2026-11`)
- **Locked OOS Holdout Start:** `2025-11-01` (13 untouched months: `2025-11-01` → `2026-11-30`)

---

## 1. Hypothesis & Economic Mechanism

Perpetual futures funding rates are a structural transfer paid by leveraged directional traders. Combining **realized funding carry**, **spot-perp basis**, **real taker order-flow imbalance**, and **cross-sectional momentum/reversal** across a 56-coin survivorship-clean USD-M perp universe should produce a positive, net-of-cost cross-sectional ranking edge.

## 2. Verified Data Schemas & Anti-Leakage Rules

All schemas verified directly against live `data.binance.vision` archives (`2021-01` through `2026-11`):

1. **Headerless pre-2022 CSVs:** Pre-2022 klines and premium index ZIPs omit headers (`1609459200000,...`), while `2022-04+` and funding archives include headers. `fetch_data.py` checks `first_cell.isdigit()` and injects canonical column names when headerless.
2. **Zombie zero-volume rows:** Migrated/delisted pairs (e.g., `FTMUSDT-1d-2026-01.zip`) emit flat frozen bars with `quote_volume == 0` and `count == 0`. All zero-volume/zero-count rows are dropped before feature or return computation.
3. **Exact funding timestamp boundary (handles `+2–9 ms` jitter & 1h/4h/8h intervals):**
   - Round `calc_time` to nearest hour (`round("1h")`).
   - **Causal feature `funding_1d(D)`:** sum of settlements with `dt_hr.floor("D") == D` (`00:00, 08:00, 16:00` UTC — settled before day `D` closes at `23:59:59.999`).
   - **Post-entry realized funding `fwd_funding_1d(D)`:** sum of settlements in `(D+1 00:00, D+2 00:00]` (excludes the midnight tick ~2 ms after close, includes `(D+1) 08:00, 16:00` + `(D+2) 00:00`).
4. **Exact perp total-return target (antisymmetric long/short):**
   For horizon $h \in \{1, 3, 7\}$ contiguous calendar days (missing calendar days yield `NaN`, never gap-stitched):
   $$r^{\text{long}}_{t \to t+h} = \frac{C_{t+h} - C_t}{C_t} - \sum_{k=1}^{h} F^{\text{post}}_{t+k}, \qquad r^{\text{short}}_{t \to t+h} = -r^{\text{long}}_{t \to t+h}$$
5. **Non-overlapping evaluation:** `rebalance_step = h` (`purge_bars = max(h + 1, 2)`, `embargo_bars = max(h, 2)`) so multi-day returns never double-compound or inflate Sharpe.

## 3. 56-Coin Survivorship-Clean Universe

- **Large-Cap Majors (10):** `BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT, XRPUSDT, ADAUSDT, DOGEUSDT, AVAXUSDT, LINKUSDT, DOTUSDT`
- **Legacy L1 / PoW / Infra (12):** `LTCUSDT, BCHUSDT, ATOMUSDT, ETCUSDT, FILUSDT, NEARUSDT, ALGOUSDT, VETUSDT, HBARUSDT, ICPUSDT, TRXUSDT, XLMUSDT`
- **2023–2026 Cycle L1 / L2 (7):** `APTUSDT, ARBUSDT, OPUSDT, SUIUSDT, INJUSDT, TIAUSDT, SEIUSDT`
- **DeFi Blue Chips (7):** `UNIUSDT, AAVEUSDT, MKRUSDT, CRVUSDT, SNXUSDT, COMPUSDT, SUSHIUSDT`
- **Anti-Survivorship / Collapses / Delistings / Rebrands / High-Beta Alts (20):** `MATICUSDT, FTMUSDT, EOSUSDT, AXSUSDT, SANDUSDT, LUNAUSDT, LUNA2USDT, FTTUSDT, SRMUSDT, WAVESUSDT, OMGUSDT, RNDRUSDT, OCEANUSDT, GMTUSDT, APEUSDT, MANAUSDT, GALAUSDT, FLOWUSDT, EGLDUSDT, THETAUSDT`

**Point-in-time liquidity filter:** a symbol enters day `t`'s cross-section only when it has **≥ 30 prior valid bars** and **trailing 30-day average `quote_volume >= $5,000,000`**.

**Dashboard symbol format:** `BTCUSDT` → `BTC-USD` (matches `trading-dashboard` Crypto tab and `_RL_SYMBOL_RE`).

## 4. Causal Features (13 features, cross-sectionally rank-zscored per timestamp across eligible coins)

- **Carry & basis:** `funding_1d`, `funding_7d_mean`, `funding_30d_zscore`, `basis_close`, `basis_7d_mean`
- **Real taker order flow:** `taker_buy_ratio`, `taker_imbalance_7d`
- **Momentum, reversal & liquidity:** `ret_1d`, `ret_7d`, `ret_30d`, `vol_20d`, `vol_scaled_mom_30d`, `log_quote_vol_30d`

## 5. Pre-Registered 15-Trial Dev Grid (`2021-01-01` → `2025-10-31`, Holdout LOCKED)

For each horizon `h ∈ {1, 3, 7}` (`5` expanding purged walk-forward folds, `top_frac = 0.2`):
- `carry_baseline` (zero-param `-funding_7d_mean`) at baseline `(fee=5, spread=5)` bps — 3 trials
- `ridge` (`l2=10.0`) at baseline `(5, 5)`, maker `(2, 3)`, and stressed `(10, 10)` bps — 9 trials
- `xgboost` (`max_depth=3, n_estimators=120, lr=0.05, reg_lambda=5.0`) at baseline `(5, 5)` bps — 3 trials

## 6. Stage 1 Pass Criteria (Before Unlocking Holdout Vault)

- Mean cross-sectional Rank IC > `0.02`
- Net-of-cost Sharpe > `1.0` at baseline `(5, 5)` bps (10 bps one-way / 20 bps round-trip)
- Multi-trial Deflated Sharpe Ratio (`dsr_multi_trial` across all 15 trials) > `0.95`
- Single-shot `--unlock-holdout` confirms positive net Sharpe and matching IC sign

## 7. Workstation Extension Path (3990X + 3090 Ti + 3080)

- Scale `fetch_data.py --interval 4h` and expand universe to 100+ pairs.
- Plug GPU LightGBM/XGBoost shards into `scripts/run_experiment.py --worker-id <id> --num-workers <N> --gpu <0|1>`.
- Only escalate to execution/sizing RL (`src/trading_env.py`) if Stage 1 clears the untouched holdout vault.
