# Hypothesis: `edgar_diff_v1`

- **Status:** Pinned — Next Open Item (Track 2 local pilot design vetted 2026-12-27; implementation paused until resumed)
- **Market:** `stocks`
- **Branch:** `exp/edgar-diff-v1`
- **Locked OOS Holdout Start:** `2025-11-01` (aligned with `crypto_carry_v2`; never touched until dev gates clear and single-shot unlock is approved)

## 1. Hypothesis & 3-Layer Ablation
Information-processing latency in unstructured corporate disclosures (quarter-over-quarter / year-over-year same-form `10-K`↔`10-K` and `10-Q`↔`10-Q` semantic changes) produces slow-moving cross-sectional return predictability — strongest outside the top mega-caps. Alpha is tested in 3 strictly incremental layers so each model tier must justify its compute cost:

- **Layer 1 (Lexical / *Lazy Prices*):** TF-IDF cosine distance, Jaccard token diff, net length delta, and risk-word delta (zero-GPU baseline).
- **Layer 2 (FinBERT):** `ProsusAI/finbert` (`bf16`) sentiment/tone shift on changed prose snippets.
- **Layer 3 (Local LLM):** `gemma4:12b` via Ollama (`127.0.0.1:11434`) locally — or 14B–32B quantized models on the workstation RTX 3090 Ti (24 GB) — emitting structured JSON scores (`risk_delta`, `guidance_tone`, `novelty`, `confidence`) cached resumably to gitignored `artifacts/llm_scores.jsonl`.

## 2. Dataset, Timestamp Discipline & Survivorship Check
- **Source:** Free SEC EDGAR REST API (`company_tickers.json`, `data.sec.gov/submissions/CIK*.json`, `www.sec.gov/Archives/edgar/data/...`), polite rate limit `<= 8 req/s`.
- **Auth / User-Agent:** compliant `SEC_USER_AGENT` (`AppName/1.0 (contact@domain.tld)` — `@localhost` returns `HTTP 403`) stored strictly in gitignored `.env` (never committed or echoed).
- **Timestamp discipline:** convert `acceptanceDateTime` to `America/New_York`; filings accepted at/after `16:00 ET` or on non-trading days map to the next NYSE trading session's close (`t_eff`) — zero look-ahead. Causal forward-fill is capped at `<= 95` calendar days.
- **Cleaning:** strip inline-XBRL `<ix:header>` blocks and numeric tables via `bs4`; extract compact ~1,500-token changed-prose diffs per same-form pair.
- **Universe & Survivorship:** fixed 25–50 stock diversified pilot across 11 GICS sectors (document survivorship bias explicitly in `REPORT.md`, judge on cross-sectional Rank IC and market-neutral spread rather than long-only return). Expand to 500+ tickers on the workstation.
- **Cache path:** `experiments/edgar_diff_v1/artifacts/` (gitignored — raw filings, prose diffs, embeddings, `llm_scores.jsonl`).

## 3. Cost Model, Horizon & Validation
- `horizon_days = 21`, `rebalance_step = 21`, `purge_bars = 22`, `embargo_bars = 21`.
- `fee_bps = 2.0`, `spread_bps = 5.0` (stress up to `10–15` bps for mid/small-caps).
- Capacity / impact check: `src/market_impact.py` (Almgren-Chriss).
- 6-trial dev grid comparing Layer 1, Layer 2, Layer 3, and combined ranks under multi-trial DSR.

## 4. Hardware Plan (Local Pilot vs Workstation Scale-Out)
- **Local Windows pilot:** RTX 5070 Ti (16 GB Blackwell `sm_120`, keep `.venv` `torch` `cu128+` untouched — never overwrite with `cu124`) + local Ollama / HuggingFace model cache.
- **Workstation scale-out:**
  - **RTX 3090 Ti (24 GB, `--gpu 0`):** local 14B–32B quantized LLM (vLLM / Ollama) generating structured JSON diff scores.
  - **RTX 3080 (10/12 GB, `--gpu 1`):** FinBERT / embedding extraction + cosine similarity diffs.
  - **Threadripper 3990X + 256 GB RAM:** panel alignment, purged walk-forward / CPCV across 500+ tickers, and multi-trial DSR.

## 5. Stage 1 Pass Criteria (Pre-Registered)
- Mean cross-sectional Rank IC > `0.025`
- Net-of-cost top-minus-bottom decile spread positive after fees/spread/impact
- Multi-trial Deflated Sharpe Ratio (`dsr_multi_trial`) > `0.95`
- Single-shot `--unlock-holdout` confirms sign and stability

## 6. Pinned Pre-Run Decisions (Confirm Before Resuming)
- **Q1 — Layer 2 dependencies:** install `transformers` + `safetensors` into `.venv` for `ProsusAI/finbert` (preserving `cu128+` PyTorch), or run Layer 1 (Lexical) + Layer 3 (`gemma4:12b`) only?
- **Q2 — Pilot universe size:** 50 diversified stocks across 11 GICS sectors (~1,000–1,200 filings) vs 25 stocks (~500 filings)?
- **Q3 — EDGAR header:** configure compliant `SEC_USER_AGENT` (`AppName/1.0 (contact@domain.tld)`) in gitignored `.env`.

## 7. Dashboard Integration
Export the winning config's OOS signals with:
```bash
python scripts/run_experiment.py --exp experiments.edgar_diff_v1.spec --export-dashboard data/dashboard_signals
```
(`production_ready` remains `false` until holdout validation passes PR review.)
