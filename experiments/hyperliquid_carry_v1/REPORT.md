# Experiment Report: `hyperliquid_carry_v1` (US-Venue Gate 1 Reality Check)

- **Date:** `2026-12-27`
- **Branch:** `exp/hyperliquid-carry-v1` (branched off `exp/crypto-carry-v3` PR #7, uncommitted pending Gate 1 review)
- **Data:**
  - Hourly funding + `premium` from Hugging Face `ironflow/hyperliquid-funding` (CC-BY-NC-4.0, collected from Hyperliquid `fundingHistory`, `2023-05`–`2026-07`; bit-for-bit verified against live `/info` on `BTC` `2025-01-01`).
  - Daily OHLCV (`1d`) from live Hyperliquid `POST https://api.hyperliquid.xyz/info` `candleSnapshot`.
  - Panel: **`65` coins** (`44` Binance `UNIVERSE_56` overlaps including **`5` delisted**: `MATIC`, `RNDR`, `FTM`, `MKR`, `FTT` + `21` top HL-native perps), **`64,639` rows**, `2023-05-01` → `2026-12-28`, `0` errors.
- **Dev Window:** `2023-05-01` → `2025-10-31` (`n = 886` continuous days; `4` expanding purged walk-forward folds).
- **Holdout Vault (`>= 2025-11-01`):** **`LOCKED`** in the pre-registered sweep. (Section 5 reports an explicitly labeled non-virgin diagnostic.)

## Gate 1 Verdict

- **HL-native signal (pre-registered): `FAIL`** — `hl_carry_basis_b30_t3_vt15` loses **`-0.488` Net SR** (`-30.8%` DD, Mean IC `+0.002`). **Do NOT trade Hyperliquid's own funding rank.**
- **Cross-venue result (`Binance signal -> Hyperliquid execution`): promising, post hoc, below the `1.5` gate once Hyperliquid's own liquidity rule applies.** The original `+2.144` Net SR (`10 bp RT`) reproduces, but 28% of its coin-days fail this experiment's `$1M` volume / 30-bar rule. With the rule applied it is **`+1.285`** (`+1.030` at `19 bp RT`), and **`+0.949`** one day late. It was never pre-registered. See sections 7 to 9.
- **Access:** Hyperliquid's terms bar US residents from its site (section 9). Research only.

---

## 1. Pre-Registered 6-Trial Dev Leaderboard (HL-Native Signal, Holdout Locked)

| # | Trial | Mean IC | Net SR | Max DD | Turn | DSR(6) | Gates (`SR>1.5 / DD>-35% / DSR>0.95`) |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | `hl_carry_basis_b30_t3_vt15` | `+0.002` | `-0.488` | `-30.8%` | `0.26` | `0.0199` | `1/3` (DD) |
| 2 | `hl_carry_b30_t3_vt15` | `-0.000` | `-0.59` | `-35%` | `0.25` | `0.013` | `1/3` (DD) |
| 3 | `hl_carry_b30_t3_vt20` | `-0.000` | `-0.64` | `-43%` | `0.32` | `0.011` | `0/3` |
| 4 | `hl_carry_basis_b30_t3_vt15_taker` | `+0.002` | `-0.72` | `-36%` | `0.26` | `0.008` | `0/3` |
| 5 | `hl_carry_basis_unhedged_t3_vt15` | `+0.002` | `-0.78` | `-42%` | `0.23` | `0.006` | `0/3` |
| 6 | `hl_carry_unhedged_t3_vt15` | `-0.000` | `-0.86` | `-47%` | `0.21` | `0.004` | `0/3` |

---

## 2. Data Alignment & Cross-Venue Funding Correlation (Hyperliquid vs Binance)

Data alignment verified zero lag/unit bugs:
- Daily return correlation: **`lag0 = 0.99977`** (`lag-1 = -0.0009`, `lag+1 = -0.0010`)
- `BTC-USD` close ratio (`HL / BN`): mean `1.00032` (`std 0.00045`)
- Median volume ratio (`HL / BN`): `0.0245` (~2.5% of Binance notional)

| Window | Coin-Days | Coins | Span | Pearson | Spearman | Median Coin Corr | Mean Spread (HL−BN) | Ann. Spread |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `ALL_OVERLAP` | `42,015` | `43` | `2023-05-12..2026-07-31` | **`0.8277`** | `0.6989` | `0.7292` | `+1.187 bps/day` | `+4.33%` |
| `DEV_LT_2025_11_01` | `31,453` | `41` | `2023-05-12..2025-10-31` | `0.7274` | `0.7096` | `0.7362` | `+1.415 bps/day` | `+5.16%` |

---

## 3. Forensic Root Cause: Why HL-Native Failed While Collecting `+36%` Funding

Funding-carry vs price-reversion decomposition (dev `< 2025-11-01`, `10 bp RT`):

| Portfolio | Gross SR | Net SR | Max DD | Sum Price | Sum Fund | BTC Beta | Peak Gross Lev | Worst Day |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hl_carry_unhedged_10bp` | `-0.850` | `-1.051` | `-48.05%` | `-77.05%` | `+37.38%` | `-0.0403` | `2.00x` | `-7.83%` |
| `hl_carry_b30_6bp` | `-0.385` | `-0.528` | `-34.03%` | `-53.82%` | `+36.16%` | `-0.0221` | `2.75x` | `-6.97%` |
| `hl_carry_b30_10bp` | `-0.385` | `-0.623` | `-36.30%` | `-53.82%` | `+36.16%` | `-0.0221` | `2.75x` | `-6.98%` |
| `hl_carry_b30_19bp` | `-0.385` | `-0.838` | `-41.86%` | `-53.82%` | `+36.16%` | `-0.0220` | `2.75x` | `-7.00%` |
| `hl_carry_b30_40bp` | `-0.385` | `-1.339` | `-53.03%` | `-53.82%` | `+36.16%` | `-0.0219` | `2.75x` | `-7.03%` |
| `hl_cb_b30_10bp` | `-0.227` | `-0.489` | `-31.78%` | `-47.03%` | `+37.04%` | `-0.0272` | `2.75x` | `-6.97%` |
| `hl_basis_only_10bp` | `-0.316` | `-0.585` | `-38.77%` | `-51.23%` | `+37.15%` | `-0.0274` | `2.75x` | `-6.98%` |
| `hl_flipped_funding_10bp` *(sign check)* | `+0.236` | `-0.001` | `-24.84%` | `+48.03%` | `-37.26%` | `+0.0213` | `2.75x` | `-4.51%` |

Year-by-year `hl_carry_b30_10bp`:
- `2023` (`n=216`): Net SR `-0.053`, Cum `-2.37%`, Price `-14.42%` / Fund `+16.16%`, Beta `+0.0411`
- `2024` (`n=366`): Net SR `-0.660`, Cum `-11.44%`, Price `-18.86%` / Fund `+11.82%`, Beta `-0.0153`
- `2025` (`n=304`): Net SR `-1.137`, Cum `-16.83%`, Price `-20.54%` / Fund `+8.18%`, Beta `-0.0693`

**Cross-venue IC matrix** (both venues eligible, dev):
- `corr(sc_hl, sc_bn) = 0.4521` (funding tails differ sharply: HL `q05/q95 = -10.7 / +22.9 bps/d` vs BN `-7.0 / +15.6 bps/d`; `funding_1d == 0.0003` on `20.0%` of HL rows vs `30.7%` of BN rows).
- `IC(hl_sc -> hl_fwd) = +0.0017` | `IC(hl_sc -> bn_fwd) = -0.0094`
- **`IC(bn_sc -> hl_fwd) = +0.0281`** | `IC(bn_sc -> bn_fwd) = +0.0274`
- HL-native non-Binance coins (`HYPE`, `kPEPE`, `ENA`, etc.): `IC = -0.0338`; HL-Binance overlaps using HL funding: `IC = +0.0019`.

**Interpretation:** Hyperliquid's own retail-skewed funding behaves like momentum chasing (high funding predicts continued rallies, losing `-54%` on the price leg despite earning `+36%` funding). Binance's deeper institutional funding/basis/taker curve captures mean-reverting crowding.

---

## 4. Cross-Venue Oracle: Binance Signal → Hyperliquid Execution

> This section first called Hyperliquid US-accessible. Its terms say otherwise: see section 9.

Same exact overlapping universe, `b30_hedged_t3_vt15` executed on **Hyperliquid prices & Hyperliquid funding** using **Binance `data.binance.vision` scores only** (no Binance account or trades required; daily `klines` + `premiumIndexKlines` confirmed `200 OK` on `2026-12-26`):

| Strategy (Signal → HL Exec) | Cost RT | `n` | Gross SR | **Net SR** | **Max DD** | Cum Ret | Turn | **BTC Beta** | Sum Price | Sum Fund | Worst Day | Peak Lev |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bn_carry_hl_exec_6bp` | 6 bp | 905 | `+1.833` | `+1.646` | `-24.4%` | `+94.8%` | `0.295` | `-0.0165` | `+55.8%` | `+22.5%` | `-4.80%` | `2.37x` |
| `bn_carry_hl_exec_10bp` | 10 bp | 905 | `+1.833` | `+1.522` | `-25.2%` | `+84.7%` | `0.295` | `-0.0164` | `+55.8%` | `+22.5%` | `-4.81%` | `2.37x` |
| `bn_carry_hl_exec_19bp` | 19 bp | 905 | `+1.833` | `+1.242` | `-26.8%` | `+63.8%` | `0.295` | `-0.0164` | `+55.8%` | `+22.5%` | `-4.82%` | `2.37x` |
| `bn_carry_basis_hl_exec_10bp` | 10 bp | 905 | `+2.262` | **`+1.912`** | **`-12.9%`** | `+120.9%` | `0.337` | **`-0.0095`** | `+75.9%` | `+22.4%` | `-2.68%` | `2.61x` |
| **`bn_carry_taker_hl_exec_6bp`** | 6 bp | 905 | **`+2.468`** | **`+2.273`** | `-16.2%` | `+159.5%` | `0.315` | `-0.0148` | `+90.8%` | `+17.0%` | `-4.33%` | `2.70x` |
| **`bn_carry_taker_hl_exec_10bp`** | 10 bp | 905 | **`+2.468`** | **`+2.144`** | **`-17.1%`** | `+145.1%` | `0.315` | **`-0.0149`** | `+90.8%` | `+17.0%` | `-4.34%` | `2.70x` |
| **`bn_carry_taker_hl_exec_19bp`** | 19 bp | 905 | **`+2.468`** | **`+1.851`** | `-19.1%` | `+115.7%` | `0.315` | `-0.0149` | `+90.8%` | `+17.0%` | `-4.35%` | `2.70x` |
| *Non-virgin HO (`2025-11..2026-07`)* `bn_ct_hl_exec_10bp` | 10 bp | 272 | `+1.479` | **`+1.112`** | **`-9.5%`** | `+16.6%` | `0.409` | **`-0.0068`** | `+14.0%` | `+8.4%` | `-6.80%` | `2.58x` |
| *Non-virgin HO (`2025-11..2026-07`)* `bn_ct_hl_exec_19bp` | 19 bp | 272 | `+1.479` | `+0.782` | `-11.4%` | `+10.9%` | `0.409` | `-0.0069` | `+14.0%` | `+8.4%` | `-6.83%` | `2.58x` |

Reference Binance-on-Binance exact overlap window (`n = 915`, `10 bp RT`):
- `bn_ovlp_carry_b30_10bp`: Net SR `+2.139`, DD `-26.59%`, Beta `-0.0082`, Price `+85.77%` / Fund `+23.88%`
- `bn_ovlp_carry_basis_b30_10bp`: Net SR `+2.242`, DD `-19.89%`, Beta `-0.0008`, Price `+93.80%` / Fund `+21.44%`
- `bn_ovlp_carry_taker_b30_10bp`: Net SR `+2.412`, DD `-18.52%`, Beta `-0.0099`, Price `+107.87%` / Fund `+19.49%`

---

## 5. Binance `crypto_carry_v3` Non-Virgin Holdout Diagnostic (`>= 2025-11-01`)

> **Explicitly non-virgin diagnostic:** `v2`'s holdout motivated the `v3` BTC-beta hedge. `crypto_carry_v3/leaderboard.csv` and `REPORT.md` were NOT modified.

| Portfolio | `n` | Gross SR | Net SR | Max DD | Cum Ret | Turn | BTC Beta | Sum Price | Sum Fund | Worst Day | Peak Lev |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2_unhedged_t3_vt15_HO` | 394 | `+2.266` | `+1.624` | `-12.23%` | `+35.8%` | `0.326` | `-0.1398` | `+31.9%` | `+13.3%` | `-3.58%` | `2.00x` |
| `b30_hedged_t3_vt15_HO` | 394 | `+2.026` | `+1.271` | `-11.40%` | `+26.0%` | `0.376` | **`-0.0114`** | `+26.0%` | `+13.7%` | `-4.24%` | `2.59x` |

Quarter-by-quarter (`2025Q4`–`2026Q4`):
- `2025Q4`: `v2` `+16.71%` (beta `-0.141`) | `v3` `+15.13%` (beta `-0.093`)
- `2026Q1`: `v2` `+5.54%` (beta `-0.158`) | `v3` `+0.93%` (beta `-0.006`)
- `2026Q2`: `v2` `+15.29%` (beta `-0.097`) | `v3` `+18.95%` (beta `+0.018`)
- `2026Q3`: `v2` `-9.02%` (beta `-0.091`) | `v3` `-7.85%` (beta `+0.021`) — *alt-dispersion drawdown, not BTC beta*
- `2026Q4`: `v2` `+5.10%` (beta `-0.192`) | `v3` `-1.07%` (beta `-0.003`)

---

## 6. Recommended Gate 1 Decision

> Written before the section 7 correction. Read the oracle recommendation in that light.

Do **not** wire Hyperliquid-native funding into TradeView. Instead, if proceeding to Phases 2–3, pivot the live snapshot script (`scripts/live_carry_snapshot.py`) to the **Cross-Venue Oracle architecture**:
1. Pull keyless daily **Binance Vision** (`klines` + `premiumIndexKlines` + `fundingRate` — zero account, zero geo-block) to compute the `carry_taker` / `carry_basis` cross-sectional signal on the overlapping liquid universe.
2. Execute / track fills, funding, and `BTC-USD` beta hedging on **Hyperliquid** (US-accessible venue), with `production_ready: false` until forward paper-tracking confirms live slippage & execution fills (`10 bp RT` maker/mid-taker vs `19 bp RT` taker stress).

---

## 7. Correction: Cross-Venue Result Rechecked (2026-12-28)

Dev only (`< 2025-11-01`). Reproduce with `python -m experiments.hyperliquid_carry_v1.cross_venue_check` (all rows in `cross_venue_check.csv`).

**Binance `carry_taker` signal, executed on Hyperliquid:**

| Case | Coin-days | Net SR `10 bp` | Net SR `19 bp` | Max DD `10 bp` |
|---|---:|---:|---:|---:|
| As reported in section 4 | `31,142` | `+2.144` | `+1.851` | `-17.1%` |
| Look-ahead coin selection fixed | `31,523` | `+2.157` | `+1.865` | `-17.1%` |
| **Hyperliquid eligibility applied** | `22,604` | **`+1.285`** | **`+1.030`** | `-14.4%` |

> `+1.285` assumes trading at the UTC close, before the signal files are published. See [section 8](#8-execution-delay-2026-12-28): one day late it is `+0.949`, with a larger drawdown.

Section 4 checked liquidity on Binance only. Of the `31,523` coin-days it could trade, `8,919` (28%) fail the rule the pre-registered test used: `7,817` have a 30-day average Hyperliquid volume under `$1M`, and `1,102` have under 30 bars of history. Costs were flat, so nothing charged for that illiquidity.

**Same formula on the same coin-days, so only the signal venue differs (`10 bp RT`):**

| Formula | Binance signal | Hyperliquid signal |
|---|---:|---:|
| `carry` | `+1.163` | `+0.022` |
| `carry_basis` | `+0.830` | `-0.343` |

- The Binance signal's advantage is real in this window, not a product of different coins or dates.
- `carry_taker` has no Hyperliquid equivalent, because that venue has no historical taker-flow data.
- This was not pre-registered, and three Binance variants were tried. Only forward paper tracking or unseen data can confirm it.
- `leaderboard.csv` was not regenerated and predates the harness fix in PR #11.

## 8. Execution Delay (2026-12-28)

Dev only (`< 2025-11-01`), descriptive. Same command and CSV as section 7 (cases `same_coin_days_delay_1d`, `_2d`). Binance `carry_taker` signal on Hyperliquid-eligible coin-days: the same scores, with each coin's realized return taken 1 or 2 calendar days later. Vol targeting uses the shifted returns too, but only those already known when the signal is computed.

| Trade timing | Net SR `10 bp` | Net SR `19 bp` | Max DD `10 bp` | Max DD `19 bp` |
|---|---:|---:|---:|---:|
| At the close (section 7) | `+1.285` | `+1.030` | `-14.4%` | `-15.9%` |
| 1 day late | `+0.949` | `+0.699` | `-24.3%` | `-26.0%` |
| 2 days late | `+0.758` | `+0.510` | `-26.1%` | `-28.5%` |

- The published result trades at the UTC close, but Binance Vision published the last five days' files (checked 2026-12-28) about 8-11 hours after it.
- The real delay is under a day, so the 1-day case is a conservative benchmark. It is not an estimate of the executable result.
- The forward test that measures the actual delay cost is pre-registered in `FORWARD_TEST.md`.

## 9. Corrections (2026-12-29)

Sections 7 and 8 now show corrected figures. Section 4 keeps the numbers as first published.

- **Delayed cases sized positions with a return not yet known.** The vol target for day D used the return that ends one day after the signal is computed (two days after, in the 2-day case). These cases now skip the latest 1 or 2 returns.
- **The last dev day was priced with a holdout close.** Returns for 2025-10-31 exit at the 2025-11-01 close. That day is now blank, so each case has one day less.

| Binance `carry_taker`, net SR | Before, `10 bp` / `19 bp` | After, `10 bp` / `19 bp` |
|---|---:|---:|
| At the close | `+1.318` / `+1.063` | `+1.285` / `+1.030` |
| 1 day late | `+1.066` / `+0.814` | `+0.949` / `+0.699` |
| 2 days late | `+0.930` / `+0.678` | `+0.758` / `+0.510` |

**US access.** Hyperliquid's [terms of use](https://app.hyperliquid.xyz/terms) (last updated June 15, 2026, read 2026-12-29) say in 1.6 that the site is not available to people who live or are located in the United States, and 3.1.5 bars VPNs and similar ways around that. They also say the site is not the only way to reach the network. Whether direct access is lawful for a US person was not established. Treat this strategy as research only.
