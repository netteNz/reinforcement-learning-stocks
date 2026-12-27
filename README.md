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

## Current Status & Open Direction (2026-12-27)

| Track / Item | Status | Summary |
|---|---|---|
| `crypto_carry_v2` (Track 1) | **Holdout Passed** | `carry_taker_t3_vt15` cleared 3/3 dev gates and printed `+1.595` net Sharpe (`+39.5%` net, `-12.2%` max DD) on the untouched 394-day holdout (`2025-11-01` → `2026-11-29`, `BTC -47.9%`). Caveat: holdout `BTC` beta `-0.151` (`2026Q3` `-9.0%`). |
| `edgar_diff_v1` (Track 2) | **Pinned — Next Open Item** | 3-layer SEC EDGAR `10-K`/`10-Q` filing-diff ablation (lexical → `ProsusAI/finbert` → `gemma4:12b`), 25–50 stock local pilot, `holdout_start = 2025-11-01` locked. |
| `crypto_carry_v3` | **Queued (Workstation)** | 30d rolling `BTC`-beta hedge toward `0.00`, `4h` cadence, 100+ USD-M perp pairs, GPU `rank:pairwise`. |
| US-Venue Carry Validation | **Queued** | Cross-validate funding rates and execution friction on Hyperliquid / dYdX v4 (Binance Futures is US geo-blocked). |
| TradeView v2 UI Integration | **Queued** | Surface `schema_version: 2` `research_metrics` and `rankings_<exp_id>.json` in `trading-dashboard`. |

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

# Export winning signals to TradeView v2 JSON
python scripts/run_experiment.py --exp crypto_carry_v2 --export-dashboard data/dashboard_signals

# Run test suite
pytest tests/ -q

# Legacy Streamlit analytics dashboard (http://localhost:8501)
streamlit run src/dashboard/main.py
```

## Documentation

- **`PROJECT_STATE.md`** — Current status (`2026-12-27` addendum), open items, and historical record
- **`docs/WORKSTATION_HANDOFF.md`** — Container/WSL2 setup, dual-GPU sharding, and workstation experiment queue
- **`experiments/crypto_carry_v2/REPORT.md`** — Track 1 dev & single-shot holdout results
- **`experiments/edgar_diff_v1/HYPOTHESIS.md`** — Pinned Track 2 design and pre-run decisions
- **`CLAUDE.md`** — Development guide, setup, conventions, and workflows
