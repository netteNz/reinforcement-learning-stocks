# Reinforcement Learning Stocks — Quantitative Signal Research

Isolated cross-sectional quantitative research harness (`src/research/`) with purged walk-forward validation, multi-trial Deflated Sharpe Ratio (DSR), dual-GPU sharding, and TradeView v2 signal export.

> **Legacy single-stock Binary PPO status:** **CLOSED** (`0` tickers are `production_ready: true` in `staging/models/ensemble_config.json`; `EnsembleAgent` enforces the safety gate unless `allow_unvalidated=True` is passed explicitly for offline diagnostics).

## Quick Start

**Windows (PowerShell):**
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-research.txt
```

**macOS/Linux (Bash):**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-research.txt
```

*(Note: on Blackwell RTX 50-series GPUs, keep `cu128+` PyTorch — see `docs/WORKSTATION_HANDOFF.md`.)*

## Current Status & Open Direction (2026-12-30)

| Track / Item | Status | Summary |
|---|---|---|
| `crypto_carry_v2` (Track 1) | **Holdout Passed** (`PR #4`, re-checked `PR #11`/`#12`) | `carry_taker_t3_vt15` printed `+1.595` net Sharpe (`-12.2%` max DD) on the untouched 394-day holdout (`BTC -47.9%`, caveat: `-0.151` beta). After PR #11/#12 fixes: dev best-known `+1.543` (`3/3`), **fragile** — `+1.463` under `+50%` terminal stress **fails the `1.5` Sharpe gate (`2/3`)**. |
| `edgar_diff_v1` (Track 2) | **Merged — NO-GO at 25 stocks** (`PR #6`) | 25-stock 3-layer pilot (`672` scored diffs, holdout locked). `lexical_only`: `Mean IC +0.0405`, `Net SR -0.019`, `1/3` gates. FinBERT/LLM degraded Sharpe. Breadth test: see `edgar_diff_v2`. |
| `edgar_diff_v2` (Track 2) | **NO-GO — track CLOSED** | 150 small/mid caps, 9 EDGAR trials in total: primary `fulltext_yoy` `Mean IC +0.0036` (`t +0.38`), `Net SR -0.029`, `DSR(9) 0.056`; the pilot's IC did not replicate. |
| `crypto_carry_v3` | **Merged — Dev Passed** (`PR #7`, re-checked `PR #11`/`#12`) | Causal 30d `BTC`-beta hedge (`b30_hedged_t3_vt15`, holdout locked): after PR #11/#12 fixes, dev best-known `+1.698` Net SR (`3/3` gates in all stress cases; `DSR(27) = 0.953` across all v1–v3 trials; original pre-fix figure also `+1.698`, by coincidence, `BTC` beta `-0.0340 → -0.0064`). |
| `hyperliquid_carry_v1` | **Merged** (`PR #8` `d6c34c7`) | HL-native pre-registered signal **FAIL** (`-0.488` Net SR). Post-hoc Cross-Venue Oracle (`data.binance.vision` → Hyperliquid) corrected from un-gated `+2.144` to **`+1.285` Net SR @ `10 bp` RT** (`+1.030` @ `19 bp` RT, `-14.4%` Max DD, `885` dev days) after HL `$1M` 30d ADV / 30-bar rule — below `1.5` gate; paper-tracking only (`production_ready: false`). **Delay caveat:** these figures trade at the UTC close, but Binance Vision published each of the last 5 days' files 8-11h later. Trading 1 day late gives `+0.949` @ `10 bp` / `+0.699` @ `19 bp` (`-24.3%` Max DD @ `10 bp`). **Access:** Hyperliquid's terms (June 15, 2026) bar US residents from its site, so treat this as research only. |
| Live Carry Oracle & Export | **Merged** (`PR #9` `09eee03`) | v2 weight export contract + `scripts/live_carry_snapshot.py`: Hyperliquid 30d `$1M`/30-bar rule, strict JSON `null`s, `rule_version` paper log, honest cross-venue `research_metrics`. **Fails closed:** a failed Binance or Hyperliquid download, a partly published day, or a missing `BTC` hedge stops the run before anything is written. |
| TradeView Carry Book UI | **Merged & Synced on Pi** (`trading-dashboard` `PR #3`) | `GET /api/rankings`, `RESEARCH ONLY` Carry Book, 3-state `1D` markers, `text-muted` contrast, single-row toolbar. Synced `2026-12-30` to `2026-12-29` `hl_elig_30d_1m_v2` (`26` coins, `net_sharpe: 1.2849`). |
| Forward Paper Test | **Running (manual, `t_0` logged)** | `python scripts/run_daily_carry.py` logs, scores, and syncs to Pi when `CARRY_SYNC_TARGET` is set. First usable book: `2026-12-29` (`13` legs, `0` missing marks). Rules frozen in `experiments/hyperliquid_carry_v1/FORWARD_TEST.md`. Paper only. |
| `crypto_carry_4h_v1` (Phase 4A) | **NO-GO — learned ranking CLOSED** | 603 perps, 4h features, one decision a day: `xgb_rank` `Net SR +0.117`, `DSR(36) 0.028`, 4 of 6 gates failed; fixed-formula control `+1.253`. |
| `okx_carry_oracle_v1` | **NO-GO — zero-lag REST oracle CLOSED** | `43/56` OKX `1Dutc` perps (`36` matched HL-eligible, `885` dev days): `okx carry` `+1.385` vs `bn_d1` `+0.859` @ `10bp` (`-18.3%` DD @ `19bp` PASS), failed Gate 1 (`NW-t +0.95`, `DSR(38) 0.4659`) and Gate 3 (`2023` `-0.579`). |

## Key Features

- **Anti-overfit research harness (`src/research/`)** — purged/embargoed walk-forward CV, locked single-shot holdout vault, multi-trial DSR, Rich CLI leaderboard viewer
- **Multi-worker / dual-GPU sharding** — race-free per-worker CSV shards merged with `--merge-shards`
- **TradeView v2 signal export** — backward-compatible JSON contract (`production_ready: false` for exploratory runs)
- **Legacy RL stack (archived/gated)** — Binary PPO, exit manager, and Streamlit signal analytics dashboard

## Common Commands

```bash
# 2-minute zero-network harness smoke test
python scripts/run_experiment.py --exp experiments._template.spec --smoke --merge-shards

# View validated crypto_carry_v2 leaderboard (Rich CLI)
python scripts/run_experiment.py --exp crypto_carry_v2 --view-only

# Export winning signals to TradeView v2 JSON (explicit trial override)
python scripts/run_experiment.py --exp crypto_carry_v3 --export-trial b30_hedged_t3_vt15 --export-dashboard data/dashboard_signals

# Daily carry run: log the book, score the forward paper test, sync the dashboard (if configured)
python scripts/run_daily_carry.py

# Run test suite
pytest tests/ -q

# Legacy Streamlit analytics dashboard (http://localhost:8501)
streamlit run src/dashboard/main.py
```

## Documentation

- **`PROJECT_STATE.md`** — Current status (`2026-12-28` addendum), open items, and historical record
- **`docs/WORKSTATION_HANDOFF.md`** — Container/WSL2 setup, dual-GPU sharding, and workstation experiment queue
- **`experiments/crypto_carry_v2/REPORT.md`** — Track 1 dev & single-shot holdout results
- **`experiments/crypto_carry_v3/REPORT.md`** — Causal `BTC`-beta hedge dev results (`b30_hedged_t3_vt15`)
- **`experiments/edgar_diff_v1/REPORT.md`** — 25-stock 3-layer EDGAR pilot results & breadth diagnosis
- **`experiments/edgar_diff_v2/REPORT.md`** — 150-stock lexical breadth test that closed the EDGAR track
- **`experiments/crypto_carry_4h_v1/REPORT.md`** — 4h-feature ranker test that closed learned ranking for crypto carry
- **`experiments/okx_carry_oracle_v1/REPORT.md`** — Zero-lag OKX oracle check (`1/3` gates, closed negative, `DSR(38)`)
- **`experiments/edgar_diff_v1/HYPOTHESIS.md`** — Pinned Track 2 design and pre-run decisions
- **`CLAUDE.md`** — Development guide, setup, conventions, and workflows
