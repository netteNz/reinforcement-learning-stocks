---
title: EDGAR Pilot, Carry v3 Beta Hedge, Hyperliquid Cross-Venue Oracle & Pi Carry Book Deploy
date: 2026-12-28
status: completed
tags:
  - session-note
  - quant-research
  - crypto-carry
  - hyperliquid
  - edgar-diff
  - tradeview
  - raspberry-pi
repos:
  - netteNz/reinforcement-learning-stocks
  - netteNz/trading-dashboard
head_commits:
  reinforcement-learning-stocks: 0e76ef6
  trading-dashboard: 1f940fb
prs:
  - reinforcement-learning-stocks#6
  - reinforcement-learning-stocks#7
  - reinforcement-learning-stocks#8
  - reinforcement-learning-stocks#9
  - reinforcement-learning-stocks#11
  - reinforcement-learning-stocks#12
  - trading-dashboard#3
---

# Session Note — EDGAR Pilot, Carry v3, Live Cross-Venue Oracle & Pi Deploy (2026-12-28)

> [!abstract] Executive Summary
> This session merged **Track 2 (`edgar_diff_v1`, PR #6)** and **Track 1 (`crypto_carry_v3`, PR #7)** into `main`, validated US-venue execution on **Hyperliquid (`exp/hyperliquid-carry-v1`, PR #8 merged)** — uncovering the **Cross-Venue Oracle** (`data.binance.vision` keyless signal → Hyperliquid execution) — fixed the v2 weight export contract and built **`scripts/live_carry_snapshot.py` (`feature/carry-export-live-oracle`, PR #9 merged)**, and shipped the live **Carry Book + 3-state markers + UI contrast polish** in `trading-dashboard` (**PR #3 merged as `1f940fb`**, built for `linux/arm64`, deployed & verified healthy on Raspberry Pi with `43` read-only mounted signal JSONs).

Follows [[session-2026-12-27-research-harness-crypto-carry-and-edgar-pin]]. See [[PROJECT_STATE]] and [[WORKSTATION_HANDOFF]] for live repository state and Phase 4 scale-out queue.

---

## 1. PR & Commit Ledger

### `netteNz/reinforcement-learning-stocks` (`main` @ `0e76ef6`)

| PR / Commit | Status | Scope | Key Changes & Verification |
|---|---|---|---|
| PR #6 (`bc9209f`) | **Merged** | `exp/edgar-diff-v1` | 25-stock 3-layer SEC EDGAR `10-K`/`10-Q` filing-diff pilot (`672` scored diffs, `46,625` panel rows, holdout locked `>= 2025-11-01`). `lexical_only` top trial (`Mean IC +0.0438`, `IC-IR +0.225`, `Net SR +0.051`, `Max DD -20.4%`, `DSR(6) 0.1190`, `1/3` gates); FinBERT/LLM layers degraded net Sharpe (`-0.084` to `-0.364`). Verdict: **NO-GO at 25 stocks** — scale breadth first (`edgar_diff_v2`). |
| PR #7 (`35fc2c1`) | **Merged** | `exp/crypto-carry-v3` | Causal 30d/60d rolling `BTC`-beta hedge overlay on cached 56-coin `1d` panel (holdout locked `>= 2025-11-01`). Original pre-fix `b30_hedged_t3_vt15`: `Net SR +1.698`, `Max DD -22.3%`, `DSR(6) 0.9920`, `Mean IC +0.0245`, continuous dev `BTC` beta `-0.0340 → -0.0064`. |
| PR #11 (`2828ccc`) | **Merged** | `fix/lookahead-coin-selection` | Removed `fwd_return` look-ahead from coin selection, booked real returns/beta for unscored tranche-held coins, added `realized_return`. Dev best-known: `v3` `b30_hedged_t3_vt15` `+1.689` (`3/3` gates in all stress cases; `DSR(27) = 0.951`); `v2` `carry_taker_t3_vt15` `+1.536` (`3/3` best-known, **fails** the `1.5` Sharpe gate at `+1.456` under `+50%` terminal stress, `2/3`). |
| PR #8 (`d6c34c7`, from `153e095`) | **Merged** | `exp/hyperliquid-carry-v1` | HL-native pre-registered signal **FAIL** (`-0.488` Net SR). Post-hoc Cross-Venue Oracle (`data.binance.vision` → Hyperliquid) reproduced at `+2.144` only before HL liquidity gating (`28%` of coin-days failed HL `$1M` 30d ADV / 30-bar rule); **corrected HL-eligible dev result: `+1.318` Net SR @ `10 bp` RT** (`+1.063` @ `19 bp` RT, `-14.4%` Max DD, `886` dev days) — below `1.5` gate. |
| PR #9 (`09eee03`) | **Merged** | `feature/carry-export-live-oracle` | Fixed v2 weight export contract, merged #8/#11, enforced HL 30d `$1M`/30-bar rule in `scripts/live_carry_snapshot.py` (24h volume warning only; mid-tranche rolloffs labeled; partial UTC day guard; strict JSON `null`s; `rule_version` paper log preserving `2026-12-26` v1 byte-identical; honest cross-venue `research_metrics`). |
| PR #12 (`0e76ef6`) | **Merged** | `fix/vault-boundary-purge` | Purged dev labels that crossed the holdout boundary. Dev best-known now: `v3` `+1.698` (`DSR(27) = 0.953`), `v2` `+1.543` (`+1.463` under stress, still fails), EDGAR `Mean IC +0.0405`, `Net SR -0.019`. |

### `netteNz/trading-dashboard` (`main` @ `1f940fb`)

| PR / Commit | Status | Scope | Key Changes & Verification |
|---|---|---|---|
| PR #3 (`1f940fb`, from `cf14a6e`) | **Merged & Live on Pi** | `feature/carry-v3-book` | `GET /api/rankings` with strict `RL_SIGNALS_DIR` scoping, `useRankings.js`, `RLAgentMetrics.jsx` Carry Book `<aside>` (`RESEARCH ONLY`), 3-state `rlTradeMarkers` (`Long`/`Short`/`Hedge`/`Exit`, v1-compatible), `muted: "#8b949e"` contrast token, single-row toolbar fit, `backend/tests/conftest.py` (`ENABLE_STREAM=0`). Verified: **140 backend pytest**, **13 frontend Node unit tests**, Vite build clean, GHCR multi-arch run `52227524948` green, deployed to Pi (`43` signal JSONs mounted read-only at `/data/signals`), visually verified in browser. |

---

## 2. Highlights & Key Numbers

### 2.1 `edgar_diff_v1` (25-Stock Local Pilot, Merged PR #6)
Full report: [[REPORT\|experiments/edgar_diff_v1/REPORT.md]].
- Runtime on local RTX 5070 Ti (16 GB): EDGAR fetch + `lxml` diff `10m 34s` · Layer 1 lexical `< 2s` · Layer 2 `ProsusAI/finbert` (`bf16`) `0m 07s` · Layer 3 `gemma-4-12b-abliterated` `18m 58s` (`~60 tok/s`, `1.61–1.86 s/filing`, `672/672 ok`).
- Diagnoses: (1) breadth bottleneck (`4v4` large-cap portfolio per rebalance), (2) `max_stale_days = 95` churn across Q3 `10-Q` → FY `10-K` gaps (`105–120` days), (3) dilution from `ProsusAI/finbert` (`Net SR -0.286`) and `llm_guidance_tone` (`89.9%` zeros).
- Keep for scale-out: `lex_risk_word_delta`, `lex_tfidf_dist`, and orthogonal `llm_risk_delta` (`+0.02–0.06` corr vs Layer 1).

### 2.2 `crypto_carry_v3` (Causal `BTC`-Beta Hedge, Merged PR #7)
Full report: [[REPORT\|experiments/crypto_carry_v3/REPORT.md]].
- `b30_hedged_t3_vt15` (`5/5` bps, dev `< 2025-11-01`, holdout locked): `Gross SR +2.264`, **`Net SR +1.698`** (vs `v2` anchor `+1.541`), `Avg Turn 0.310` (`+0.032` overhead), `Max DD -22.3%`, `Cum Ret +353.2%`, **`DSR(6) 0.9920`**.
- Continuous dev (`n = 1,736`): realized `BTC` beta cut from **`-0.0340` → `-0.0064`** (`corr -0.1007 → -0.0188`), `Net SR +2.039` @ 10 bp RT, `+1.753` @ 20 bp RT, `+1.180` @ 40 bp RT.

### 2.3 Live Cross-Venue Oracle (`scripts/live_carry_snapshot.py`, PR #9 Merged)
- **2026-12-28 audit update:** The original `2026-12-26T00:00:00Z` v1 export (`35` coins, `19` active legs, `Vol Scale 0.625x`, `Gross Lev 1.267`, `Net Exp +0.0171`) did not enforce Hyperliquid's `$1M` 30d ADV rule (`4` ineligible legs: `ATOM`, `COMP`, `TIA`, `FIL`) and mislabeled Binance-on-Binance `1.698` Sharpe under `venue: "hyperliquid"`. That original entry in `data/paper_logs/hyperliquid_carry_v1.jsonl` is preserved byte-identical (`v1`).
- Under PR #9 (`rule_version: "hl_elig_30d_1m_v2"`), the corrected `2026-12-26` Carry Book has `26` tradable coins, `14` active legs (`rolloffs=0`), `Vol Scale 0.721x`, `BTC-USD` hedge `-0.0205`, `Gross Lev 1.463`, and honest post-hoc cross-venue metrics (`net_sharpe: 1.318` @ `10 bp` RT, `1.063` @ `19 bp` RT, `max_drawdown: -0.1437`, `mean_ic/ic_ir/dsr/btc_beta: null`). `APE`, `DOT`, and `XLM` pass 30d `$1M` with `[WARN:24h<$1M]`.
- Incremental cache: `1,170` Dec-2026 rows across `45/56` Binance symbols written to `experiments/crypto_carry_v1/artifacts/live_delta_1d.parquet`; HL candle updater strips unfinished UTC days and refetches the last cached complete bar inclusive.

### 2.4 TradeView Carry Book Deployment on Raspberry Pi (PR #3 Merged)
- Compose mounts `./signals:/data/signals:ro` with `RL_SIGNALS_DIR=/data/signals` (secrets remain off-Samba at `~/.config/tradeview/.env`, `chmod 600`).
- `43` pre-fix v1 signal JSONs currently mounted on Pi (`ATOM`, `COMP`, `TIA`, `FIL` ineligible on 30d ADV, mislabeled `1.698` Sharpe) — **Pi sync intentionally held off** until the refreshed `hl_elig_30d_1m_v2` book is reviewed.
- `_rl_cache` auto-invalidates on `st_mtime`, so daily Carry Book updates require only `scp` with zero container restart.
- Browser-verified live at `http://<pi-ip>:8000` (single-row toolbar, legible `text-muted`, Carry Book rendered on `ANT` and `ATOM-USD` with `1D` markers and zero console errors).

---

## 3. Operational Findings & Pitfalls

> [!bug]- Key issues resolved this session
> 1. **Binance Vision daily funding gap (US IP):** `fapi.binance.com` returns `HTTP 451` and `daily/fundingRate/` returns `404` (monthly only). Fixed in `live_carry_snapshot.py` by reconstructing 8h funding from `daily/premiumIndexKlines/<SYM>/1h/` using linear time-weighted averaging (`r = 0.9988` vs realized Binance `funding_1d`), automatically preferring monthly realized ZIPs once published.
> 2. **Windows sandbox `pytest` hang at `[100%]`:** running `trading-dashboard` `pytest` from outside its `rootdir` caused `_pytest/cacheprovider.py` to spin inside a write-blocked `.pytest_cache`. Fixed with `-p no:cacheprovider --basetemp <scratch_dir>` (and added defensive `os.environ.setdefault("ENABLE_STREAM", "0")` in `backend/tests/conftest.py`).
> 3. **`RL_SIGNALS_DIR` sibling leakage:** `_signal_candidate_dirs` previously fell back to sibling workspace directories even when `RL_SIGNALS_DIR` was explicitly set. Scoped strictly to `[env_override]` when set.
> 4. **PowerShell inline `ssh` quoting:** avoided escaping collisions using single-quoted here-strings (`@' ... '@`) piped to `ssh -o BatchMode=yes pi`.

---

## 4. Next Steps (Ordered)

> [!todo] Open Items & Phase 4 Scale-Out Queue
> - [x] **1. Review & merge open PRs:** `reinforcement-learning-stocks` #9 (`09eee03`), #12 (`0e76ef6`) and #10 (this docs PR). `trading-dashboard` docs PR #4 is still separate.
> - [ ] **2. Review & sync updated Carry Book to Pi:** compare old v1 vs new `hl_elig_30d_1m_v2` books, then sync to `pi:/mnt/share/containers/configs/tradeview/signals/` (zero restart needed).
> - [ ] **3. Optional `1D` marker label polish:** shorten v2 marker text in `trading-dashboard/frontend/src/lib/bars.js` (e.g. `+3.9%` / `-12.3%`) to reduce crowding on dense candle clusters.
> - [ ] **4. Phase 4 — Scale-Out Alpha:**
>   - [ ] **4A (local RTX 5070 Ti):** patch `experiments/crypto_carry_v1/fetch_data.py` (`parse_kline_csv_bytes`, `parse_funding_csv_bytes`, `parse_premium_csv_bytes`) for true `4h` bucketing + GPU `xgboost` ranker (`device="cuda"`, `rank:pairwise`/`rank:ndcg`).
>   - [ ] **4B (local CPU):** `edgar_diff_v2` lexical-only breadth (`100–150` mid/small-caps, `max_stale_days=130`, `--skip-finbert --skip-llm`).
>   - [ ] **4C (`3990X` + `3090 Ti` overnight):** `500+` stocks × Gemma-4 LLM scoring (`llm_risk_delta` only if Layer 1 clears breadth→Sharpe conversion).

---

## 5. Addendum: Execution Delay & Forward Test (2026-12-28)

- PR #9 was extended before merge so missing Binance or Hyperliquid data stops the run instead of producing an altered book.
- **Delay caveat:** these figures trade at the UTC close, but Binance Vision published each of the last 5 days' files 8-11h later. Trading 1 day late gives `+1.066` @ `10 bp` / `+0.814` @ `19 bp` (`-23.6%` Max DD @ `10 bp`). Two days late: `+0.930` / `+0.678`. Dev only, holdout untouched. The real delay is under a day, so the 1-day figure is the conservative benchmark.
- **Next: forward paper test.** Nothing scores the paper log yet. Build one daily command (snapshot, score, Pi sync) that measures P&L from the Hyperliquid prices available when the book was logged, against pre-registered rules. Paper only.
