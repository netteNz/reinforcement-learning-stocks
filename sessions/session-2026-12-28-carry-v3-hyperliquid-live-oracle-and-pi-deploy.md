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
  reinforcement-learning-stocks: 35fc2c1
  trading-dashboard: 1f940fb
prs:
  - reinforcement-learning-stocks#6
  - reinforcement-learning-stocks#7
  - reinforcement-learning-stocks#8
  - reinforcement-learning-stocks#9
  - trading-dashboard#3
---

# Session Note — EDGAR Pilot, Carry v3, Live Cross-Venue Oracle & Pi Deploy (2026-12-28)

> [!abstract] Executive Summary
> This session merged **Track 2 (`edgar_diff_v1`, PR #6)** and **Track 1 (`crypto_carry_v3`, PR #7)** into `main`, validated US-venue execution on **Hyperliquid (`exp/hyperliquid-carry-v1`, PR #8 open)** — uncovering the **Cross-Venue Oracle** (`data.binance.vision` keyless signal → Hyperliquid execution) — fixed the v2 weight export contract and built **`scripts/live_carry_snapshot.py` (`feature/carry-export-live-oracle`, PR #9 open)**, and shipped the live **Carry Book + 3-state markers + UI contrast polish** in `trading-dashboard` (**PR #3 merged as `1f940fb`**, built for `linux/arm64`, deployed & verified healthy on Raspberry Pi with `43` read-only mounted signal JSONs).

Follows [[session-2026-12-27-research-harness-crypto-carry-and-edgar-pin]]. See [[PROJECT_STATE]] and [[WORKSTATION_HANDOFF]] for live repository state and Phase 4 scale-out queue.

---

## 1. PR & Commit Ledger

### `netteNz/reinforcement-learning-stocks` (`main` @ `35fc2c1`)

| PR / Commit | Status | Scope | Key Changes & Verification |
|---|---|---|---|
| PR #6 (`bc9209f`) | **Merged** | `exp/edgar-diff-v1` | 25-stock 3-layer SEC EDGAR `10-K`/`10-Q` filing-diff pilot (`672` scored diffs, `46,625` panel rows, holdout locked `>= 2025-11-01`). `lexical_only` top trial (`Mean IC +0.0438`, `IC-IR +0.225`, `Net SR +0.051`, `Max DD -20.4%`, `DSR(6) 0.1190`, `1/3` gates); FinBERT/LLM layers degraded net Sharpe (`-0.084` to `-0.364`). Verdict: **NO-GO at 25 stocks** — scale breadth first (`edgar_diff_v2`). |
| PR #7 (`35fc2c1`) | **Merged** | `exp/crypto-carry-v3` | Causal 30d/60d rolling `BTC`-beta hedge overlay on cached 56-coin `1d` panel (holdout locked `>= 2025-11-01`). `b30_hedged_t3_vt15` cleared **3/3 dev gates**: `Net SR +1.698`, `Max DD -22.3%`, `DSR(6) 0.9920`, `Mean IC +0.0245`, continuous dev `BTC` beta `-0.0340 → -0.0064`. |
| PR #8 (`db8767b`) | **Open** | `exp/hyperliquid-carry-v1` | US-venue Gate 1 validation on Hyperliquid (rebased onto `35fc2c1`). Discovered **Cross-Venue Oracle** (`data.binance.vision` keyless signal → Hyperliquid execution: `+2.144` Net SR, `-17.1%` Max DD, `-0.0149` `BTC` beta at `10 bps` RT). |
| PR #9 (`17e29ba`) | **Open** | `feature/carry-export-live-oracle` | Fixed v2 weight export contract (`validation.py`, `contract.py`, `runner.py`, `run_experiment.py`), added `scripts/live_carry_snapshot.py` (keyless daily Cross-Venue Oracle + 1h `premiumIndexKlines` TWAP funding reconstruction + idempotent `data/paper_logs/hyperliquid_carry_v1.jsonl`), generated live `2026-12-26T00:00:00Z` Carry Book (`35` coins, `19` active legs). Verified: **38 pytest passing** (`test_research_harness.py`, `test_live_carry_snapshot.py`) + exact backtest parity. |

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

### 2.3 Live Cross-Venue Oracle (`scripts/live_carry_snapshot.py`, PR #9 Open)
- `2026-12-26T00:00:00Z` Carry Book exported to gitignored `data/dashboard_signals/`: `35` tradable coins, `19` active legs (`9` longs, `9` shorts, `BTC-USD` hedge `+0.0171`), `Vol Scale 0.625x`, `Gross Lev 1.267`, `Net Exp +0.0171`.
- Backtest export parity (`crypto_carry_v3` `b30_hedged_t3_vt15`, holdout locked): `net_sharpe = 1.697969861497183`, `max_drawdown = -0.2225662693385275`.
- Incremental cache: `1,170` Dec-2026 rows across `45/56` Binance symbols written to `experiments/crypto_carry_v1/artifacts/live_delta_1d.parquet` (future daily runs fetch only 1–2 days).
- Forward paper log: `data/paper_logs/hyperliquid_carry_v1.jsonl` (gitignored, idempotent by `as_of_utc`).

### 2.4 TradeView Carry Book Deployment on Raspberry Pi (PR #3 Merged)
- Compose mounts `./signals:/data/signals:ro` with `RL_SIGNALS_DIR=/data/signals` (secrets remain off-Samba at `~/.config/tradeview/.env`, `chmod 600`).
- `43` signal JSONs synced (SHA-256 verified against local `data/dashboard_signals/`).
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
> - [ ] **1. Review & merge open PRs:** `reinforcement-learning-stocks` #8 (`exp/hyperliquid-carry-v1`), #9 (`feature/carry-export-live-oracle`), and this docs PR; `trading-dashboard` docs PR.
> - [ ] **2. Optional daily Carry Book auto-sync to Pi:** schedule `scripts/live_carry_snapshot.py` + `scp data/dashboard_signals/*.json pi:/mnt/share/containers/configs/tradeview/signals/` after UTC daily close (zero restart needed).
> - [ ] **3. Optional `1D` marker label polish:** shorten v2 marker text in `trading-dashboard/frontend/src/lib/bars.js` (e.g. `+3.9%` / `-12.3%`) to reduce crowding on dense candle clusters.
> - [ ] **4. Phase 4 — Scale-Out Alpha:**
>   - [ ] **4A (local RTX 5070 Ti):** patch `experiments/crypto_carry_v1/fetch_data.py` (`parse_kline_csv_bytes`, `parse_funding_csv_bytes`, `parse_premium_csv_bytes`) for true `4h` bucketing + GPU `xgboost` ranker (`device="cuda"`, `rank:pairwise`/`rank:ndcg`).
>   - [ ] **4B (local CPU):** `edgar_diff_v2` lexical-only breadth (`100–150` mid/small-caps, `max_stale_days=130`, `--skip-finbert --skip-llm`).
>   - [ ] **4C (`3990X` + `3090 Ti` overnight):** `500+` stocks × Gemma-4 LLM scoring (`llm_risk_delta` only if Layer 1 clears breadth→Sharpe conversion).
