# Hypothesis: `edgar_diff_v1`

- **Status:** Pre-registered (Track 2 — awaiting `spec.py` + EDGAR ingestion)
- **Market:** `stocks`
- **Branch:** `exp/edgar-diff-v1`
- **Locked OOS Holdout Start:** `2025-01-01` (never touched until final single-shot validation)

## 1. Hypothesis & Economic Mechanism
Information-processing latency in unstructured corporate disclosures (quarter-over-quarter semantic changes in 10-K/10-Q `Item 1A` Risk Factors & `Item 7` MD&A, 8-K guidance/events, and Form 4 insider cluster buys) combined with Post-Earnings Announcement Drift (**PEAD**) produces slow-moving cross-sectional return predictability — strongest outside the top 20 mega-caps.

## 2. Dataset & Survivorship Check
- **Source:** Free SEC EDGAR REST API (include a compliant `User-Agent` header; never commit credentials).
- **Timestamp discipline:** align strictly to EDGAR `acceptanceDatetime` (converted to UTC; filings accepted after 16:00 ET map to the next trading session's close/open — zero look-ahead).
- **Universe:** liquid US equities with point-in-time historical membership where available (document survivorship limits explicitly in `REPORT.md`).
- **Cache path:** `experiments/edgar_diff_v1/artifacts/` (gitignored — raw filings, diffs, embeddings, LLM JSONL outputs).

## 3. Realistic Cost & Impact Assumptions
- `fee_bps = 2.0`, `spread_bps = 5.0` (widen to `10–15` bps for mid/small-caps).
- Capacity / impact check: `src/market_impact.py` (Almgren-Chriss).
- Target horizon: `5d`, `21d`, and `63d` forward excess returns (`purge_bars >= horizon`).

## 4. Hardware Split (Workstation)
- **RTX 3090 Ti (24 GB, `--gpu 0`):** local 14B–32B quantized LLM (vLLM / Ollama) generating structured JSON scores for QoQ filing diffs (`risk_delta`, `guidance_tone`, `novelty`, `confidence`).
- **RTX 3080 (10/12 GB, `--gpu 1`):** FinBERT / embedding extraction + cosine similarity diffs vs prior quarter.
- **Threadripper 3990X + 256 GB RAM:** panel alignment, purged walk-forward / CPCV across 500+ tickers, and multi-trial DSR.

## 5. Stage 1 Pass Criteria (Pre-Registered)
- Mean cross-sectional Rank IC > `0.025`
- Net-of-cost top-minus-bottom decile spread positive after fees/spread/impact
- Multi-trial Deflated Sharpe Ratio (`dsr_multi_trial`) > `0.95`
- Single-shot `--unlock-holdout` confirms sign and stability

## 6. Dashboard Integration
Export the winning config's OOS signals with:
```bash
python scripts/run_experiment.py --exp experiments.edgar_diff_v1.spec --export-dashboard data/dashboard_signals
```
(`production_ready` remains `false` until holdout validation passes PR review.)
