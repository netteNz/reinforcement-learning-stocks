# Workstation Research Handoff

Target hardware: **Threadripper 3990X (64C/128T) · 256 GB RAM · RTX 3090 Ti (24 GB) · RTX 3080 (10/12 GB)**.

---

## 1. Clone & Branch Rules

```bash
git clone https://github.com/netteNz/reinforcement-learning-stocks.git
cd reinforcement-learning-stocks
git checkout -b exp/<your-experiment-slug> origin/main
```

- **Never push directly to `main`.**
- **Never edit `staging/models/ensemble_config.json`** from an exploratory branch (`EnsembleAgent` enforces `production_ready=true`).
- **Keep heavy data/checkpoints inside `experiments/<exp_id>/artifacts/`** (gitignored). Worker shards (`experiments/<exp_id>/shards/`) are also gitignored.

---

## 2. Environment Setup

### Option A — Docker + NVIDIA Container Toolkit (Recommended)
```bash
docker build -f Dockerfile.research -t rl-stocks-research:local .
docker run --rm -it --gpus all --shm-size=16g -v "$PWD:/workspace" rl-stocks-research:local
```

### Option B — WSL2 Ubuntu (Avoid native Windows for large sweeps)
Native Windows hits a **61-handle limit** in `SubprocVecEnv` and often pulls CPU-only `torch`. Use WSL2 Ubuntu:
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124   # Ampere (RTX 30-series); use cu128 for Blackwell (RTX 50-series / sm_120)
pip install -r requirements.txt -r requirements-research.txt
```

Confirm both GPUs are visible:
```bash
python -c "import torch; print(torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
```

---

## 3. 2-Minute Smoke Test (Zero Network)

```bash
python scripts/run_experiment.py --exp experiments._template.spec --smoke --merge-shards
pytest tests/test_research_harness.py -q

# Render an existing leaderboard with the Rich CLI viewer
python scripts/run_experiment.py --exp crypto_carry_v2 --view-only
```

Clean up smoke artifacts when done: `rm -rf experiments/_template/shards experiments/_template/leaderboard.csv`.

---

## 4. Dual-GPU & Multi-Worker Sharding

Each worker writes its own shard (`experiments/<exp_id>/shards/worker_<id>.csv`) — zero race condition on a shared CSV.

```bash
# Example: pin 2 parallel workers to separate GPUs
python scripts/run_experiment.py --exp experiments.crypto_carry_v1.spec --worker-id 0 --num-workers 2 --gpu 0 &
python scripts/run_experiment.py --exp experiments.crypto_carry_v1.spec --worker-id 1 --num-workers 2 --gpu 1 &
wait

# Merge all shards and compute multi-trial Deflated Sharpe Ratio (DSR)
python scripts/run_experiment.py --exp experiments.crypto_carry_v1.spec --merge-shards
```

Recommended GPU assignment:
- **`--gpu 0` (RTX 3090 Ti, 24 GB):** local 14B–32B LLM scoring (vLLM / Ollama) for `edgar_diff_v1`, or large sequence models.
- **`--gpu 1` (RTX 3080, 10/12 GB):** FinBERT/embeddings, GPU LightGBM/XGBoost shards.
- **CPU (3990X, 64C/128T):** purged walk-forward / CPCV, bootstrap stress grids, or vectorized env workers (`--device cpu` for small-MLP PPO).

---

## 5. Adding a New Experiment

1. Copy `experiments/_template/` → `experiments/<exp_id>/`.
2. Fill out `HYPOTHESIS.md` **before** launching compute (define `holdout_start`, cost model, survivorship check, pass gates).
3. Implement `spec.py` matching `src.research.contract.ExperimentSpec`:
   - `default_configs(smoke=False) -> list[ExperimentConfig]`
   - `load_panel(config, smoke=False) -> pd.DataFrame` (required cols: `timestamp, symbol, close, fwd_return`)
   - `compute_features(panel, config) -> pd.DataFrame` (causal, no look-ahead)
   - `fit_predict(train_X, train_y, test_X, config) -> pd.Series`
4. Keep `--unlock-holdout` **OFF** during exploration. Unlock it **once** for the final pre-registered candidate.

### Current Experiment Status & Workstation Queue

| Experiment | Status | Notes |
|---|---|---|
| `crypto_carry_v1` | Completed (`PR #3`) | Cached 56-coin USD-M perp panel (`2021-01` → `2026-11`) and alpha-trap diagnostics |
| `crypto_carry_v2` | **Holdout Passed** (`PR #4`, re-checked `PR #11`/`#12`) | `carry_taker_t3_vt15`: `+1.595` net Sharpe, `-12.2%` max DD on 394-day holdout (`-0.151` `BTC` beta). Post-PR #12 dev best-known `+1.543` (`3/3`), **fragile**: `+1.463` under `+50%` terminal stress **fails the `1.5` Sharpe gate (`2/3`)** |
| `edgar_diff_v1` | **Merged — Pilot NO-GO** (`PR #6`) | 25-stock 3-layer pilot (`672` diffs, holdout locked). `lexical_only` `Mean IC +0.0405`, `Net SR -0.019` (`1/3` gates); FinBERT/LLM degraded Sharpe |
| `crypto_carry_v3` | **Merged — Dev Passed** (`PR #7`, re-checked `PR #11`/`#12`) | Causal 30d `BTC`-beta hedge (`b30_hedged_t3_vt15`, holdout locked): post-PR #12 dev best-known `+1.698` Net SR (`3/3` gates in all stress cases; `DSR(27) = 0.953`; original pre-fix figure also `+1.698`, by coincidence, dev `BTC` beta `-0.0340 → -0.0064`) |
| `hyperliquid_carry_v1` | **Merged** (`PR #8` `d6c34c7`) | HL-native pre-registered signal **FAIL** (`-0.488` Net SR). Post-hoc Cross-Venue Oracle (`data.binance.vision` → Hyperliquid) corrected from un-gated `+2.144` to **`+1.285` Net SR @ `10 bp` RT** (`+1.030` @ `19 bp` RT, `-14.4%` Max DD) after HL `$1M` 30d ADV / 30-bar rule — below `1.5` gate; paper-tracking only. **Delay caveat:** these figures trade at the UTC close, but Binance Vision published each of the last 5 days' files 8-11h later. Trading 1 day late gives `+0.949` @ `10 bp` / `+0.699` @ `19 bp` (`-24.3%` Max DD @ `10 bp`). **Access:** Hyperliquid's terms (June 15, 2026) bar US residents from its site, so treat this as research only. |
| `live_carry_snapshot.py` | **Merged** (`PR #9` `09eee03`) | v2 weight export contract + `scripts/live_carry_snapshot.py`: Hyperliquid 30d `$1M`/30-bar rule, strict JSON `null`s, `rule_version` paper log, honest cross-venue `research_metrics`. **Fails closed:** a failed Binance or Hyperliquid download, a partly published day, or a missing `BTC` hedge stops the run before anything is written |
| **Phase 4A** (`crypto_carry_4h_v1`) | **Done — learned ranking CLOSED** | 603 perps, 4h features, GPU `xgb_rank`: `Net SR +0.117`, `DSR(36) 0.028`, 4/6 gates failed; control `+1.253` |
| **Phase 4B** (`edgar_diff_v2`) | **Done — EDGAR track CLOSED** | 150 small/mid caps, 9 EDGAR trials in total: primary `fulltext_yoy` `Mean IC +0.0036` (`t +0.38`), `Net SR -0.029`, `DSR(9) 0.056`; the pilot's IC did not replicate |
| **Phase 4C** | **Skipped** | Conditional on 4B, which failed its pre-registered rule |
| `okx_carry_oracle_v1` | **Done — zero-lag REST oracle CLOSED** | `43/56` OKX `1Dutc` perps (`36` matched HL-eligible, `885` dev days): `okx carry` `+1.385` vs `bn_d1` `+0.859` @ `10bp` (`-18.3%` DD @ `19bp` PASS), failed Gate 1 (`NW-t +0.95`, `DSR(38) 0.4659`) and Gate 3 (`2023` `-0.579`) |

---

## 6. Exporting Signals to TradeView (`trading-dashboard`)

Export the winning config's OOS signals using the v2 backward-compatible schema:
```bash
python scripts/run_experiment.py \
  --exp experiments.<exp_id>.spec \
  --export-dashboard data/dashboard_signals
```

This writes:
- `data/dashboard_signals/<symbol>_signals.json` (`schema_version: 2`, `production_ready: false`, v1 keys intact so `trading-dashboard` `/api/signals/<symbol>` renders immediately)
- `data/dashboard_signals/rankings_<exp_id>.json` (latest cross-sectional ranking snapshot)

---

## 7. PR Submission Checklist

Commit only:
- `experiments/<exp_id>/HYPOTHESIS.md`
- `experiments/<exp_id>/REPORT.md` (use `REPORT.md` — `*_SUMMARY.md` is gitignored)
- `experiments/<exp_id>/spec.py` (+ small helper modules)
- `experiments/<exp_id>/leaderboard.csv` (compact merged summary)
- Optional compact exported JSONs in `data/dashboard_signals/`

Never commit: raw filings, parquet caches, model weights, `.env`, or `shards/` / `artifacts/`.
