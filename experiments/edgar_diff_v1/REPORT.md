# Experiment Report: `edgar_diff_v1` (25-Stock Local Pilot)

- **Date:** `2026-12-27`
- **Branch:** `exp/edgar-diff-v1`
- **Universe:** `UNIVERSE_25` (25 domestic US equities across all 11 GICS sectors; prefix of `UNIVERSE_50`)
- **Dataset:** `672` scored same-form `10-K`/`10-Q` filing diffs (`564` dev: `439` `10-Q` + `125` `10-K`), `46,625` daily panel rows (`2019-07-01` → `2026-11-30`)
- **Dev Window:** `< 2025-11-01` (`1,595` daily dates, `68` non-overlapping 21d rebalance periods, 5 expanding purged walk-forward folds)
- **Holdout Vault (`>= 2025-11-01`):** **`LOCKED` (untouched)**
- **Almgren-Chriss Capacity Check (`$100k` portfolio):** `2.51 bps` mean (`p95 = 2.51 bps`)
- **Pilot Verdict:** **`NO-GO AT 25 STOCKS / HOLDOUT LOCKED`** — `lexical_only` showed a genuine *Lazy Prices* Rank IC (`+0.0438`, `IC-IR +0.225`, hit rate `58.3%`), and `llm_risk_delta` had the right sign and was orthogonal to Layer 1 (`corr 0.02–0.06`), but **0/6 trials passed** `SR > 1.50` / `DSR(6) > 0.95`. The pilot cleanly diagnosed why and yields a focused scale-out recipe for the `3990X` + `3090 Ti` workstation.

---

## 1. Local Hardware & Runtime Telemetry (RTX 5070 Ti 16 GB)

| Stage | Scope | Wall-Clock | Notes |
|---|---|---:|---|
| SEC EDGAR fetch (`<= 8 req/s`) + `lxml` diff | `25/25` tickers | `10m 34s` | Clean iXBRL & numeric-table stripping |
| Layer 1 (`score_lexical`) | `672` pairs | `< 2s` | CPU (`TfidfVectorizer` + Jaccard + LM risk lexicon) |
| Layer 2 (`ProsusAI/finbert`, `bf16` CUDA) | `669` new pairs | `0m 07s` | VRAM released cleanly before Layer 3 |
| Layer 3 (`gemma-4-12b-abliterated`, `:8080`) | `669` new pairs | `18m 58s` | `enable_thinking=False`, `~60 tok/s`, `1.61–1.86 s/filing`, **`672/672 ok`** |
| 6-trial Purged WF Sweep + DSR | `6` configs | `< 5s` | `holdout_unlocked = False` |

---

## 2. Full 6-Trial Dev Leaderboard (`leaderboard.csv`, `2/5` bps, Holdout Locked)

| # | Trial | Cfg | Mean IC | IC-IR | Hit Rate | Gross SR | Net SR | Avg Turnover | Max DD | Cum Ret (Net) | DSR (`N=6`) | Gates (`SR>1.5 / DD>-35% / DSR>0.95`) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **`lexical_only`** | R21 IV | **`+0.0438`** | **`+0.225`** | **58.3%** | **`+0.135`** | **`+0.051`** | 1.731 | **`-20.4%`** | `-3.1%` | `0.1190` | `1 / 3` |
| 2 | `lexical_finbert` | R21 IV | `+0.0172` | `+0.080` | 52.4% | `+0.006` | `-0.084` | 1.749 | `-38.1%` | `-14.1%` | `0.0671` | `0 / 3` |
| 3 | `llm_risk_only` | R21 IV | `+0.0120` | `+0.058` | 52.3% | `-0.079` | `-0.154` | 1.443 | `-32.9%` | `-19.3%` | `0.0481` | `1 / 3` |
| 4 | `llm_composite` | R21 IV | `+0.0071` | `+0.033` | 53.3% | `-0.112` | `-0.185` | 1.556 | `-49.6%` | `-24.4%` | `0.0404` | `0 / 3` |
| 5 | `finbert_only` | R21 IV | `+0.0017` | `+0.007` | 50.6% | `-0.215` | `-0.286` | 1.588 | `-49.9%` | `-33.6%` | `0.0241` | `0 / 3` |
| 6 | `all_3_layers` | R21 IV | `+0.0187` | `+0.091` | 53.1% | `-0.281` | `-0.364` | 1.713 | `-48.7%` | `-36.2%` | `0.0153` | `0 / 3` |

---

## 3. Dev-Only Univariate Feature Attribution (`564` Dev Filings, `< 2025-11-01`)

| Feature | Daily Mean IC | 21d Reb IC | Zero % | Corr vs `lex_tfidf_dist` | Verdict |
|---|---:|---:|---:|---:|---|
| `lex_risk_word_delta` | **`-0.0196`** | **`-0.0191`** | 0.0% | `+0.10` | **Keep** — expected *Lazy Prices* sign |
| `lex_jaccard_diff` | **`-0.0181`** | `+0.0013` | 0.0% | `+0.98` | Drop (redundant with TF-IDF) |
| `lex_tfidf_dist` | **`-0.0137`** | `+0.0059` | 0.0% | `1.00` | **Keep** — orthogonal to `lex_risk_word_delta` |
| `lex_len_delta` | `+0.0118` | `+0.0451` | 0.0% | `-0.16` | Inspect at 500+ breadth |
| **`llm_risk_delta`** | **`-0.0148`** | **`-0.0158`** | 10.6% | **`+0.06`** | **Keep** — right sign, orthogonal (`+0.02` corr vs risk words) |
| `llm_guidance_tone` | `-0.0104` | `+0.0005` | **89.9%** | `+0.02` | **Drop on `10-K`/`10-Q`** (use `8-K` Item 2.02 if revisiting) |
| `finbert_net_sent` | `-0.0058` | `-0.0071` | 0.0% | `-0.03` | **Drop** — no edge on SEC legalese |
| `llm_confidence` | `-0.0146` | `-0.0015` | 0.0% | — | Diagnostic only (`mean 0.903`, `std 0.017`) |

**`lexical_only` year-by-year (dev, 21d non-overlapping):**

| Year | Mean IC | Hit Rate | Equal-Wt L/S Mean / mo | `n_reb` |
|---|---:|---:|---:|---:|
| 2019 | `-0.0296` | 50.0% | `-3.76%` | 2 |
| 2020 | `+0.0007` | 54.5% | `+0.48%` | 11 |
| 2021 | **`+0.0688`** | 58.3% | `+0.39%` | 12 |
| 2022 | **`+0.0740`** | 58.3% | **`+1.99%`** | 12 |
| 2023 | **`+0.0482`** | 54.5% | **`+0.91%`** | 11 |
| 2024 | `-0.0709` | 58.3% | `-1.72%` | 12 |
| 2025 (Jan–Oct) | **`+0.0267`** | 60.0% | `-0.71%` | 10 |

---

## 4. Three Structural Diagnoses

1. **Breadth bottleneck (`IR ≈ IC × √BR`):** With `~21` eligible stocks on average and `top_frac = 0.2`, each rebalance is a `4v4` large-cap portfolio (`AAPL`, `AMD`, `JPM`, `XOM`). Idiosyncratic variance overwhelms a `0.02–0.04` IC. *Lazy Prices* requires hundreds of mid/small-caps to convert IC into Sharpe.
2. **Staleness-gap churn (`avg_turnover = 1.73`):** Q3 `10-Q` (~Nov 1) to FY `10-K` (~Feb 15–28) spans `105–120` calendar days, exceeding `max_stale_days = 95`. Tickers drop to `NaN` and re-enter a tiny 4-stock bucket, creating spurious turnover.
3. **Dilution from zero-edge layers:** `finbert_only` (`Net SR -0.286`) and `llm_guidance_tone` (`89.9%` zeros) degraded `lexical_finbert`, `llm_composite`, and `all_3_layers`.

---

## 5. Workstation Scale-Out Recipe (`edgar_diff_v2`, `3990X` + `3090 Ti`)

1. **Expand universe to `500+` mid/small-cap domestic US equities** (Russell 1000/2000 liquid subset; document survivorship explicitly).
2. **Raise `max_stale_days` from `95` → `130`** to bridge the Q3 `10-Q` → FY `10-K` gap without churn.
3. **Run Layer 1 Lexical FIRST (`--skip-finbert --skip-llm`)** — `~40 min` SEC fetch at `<= 8 req/s` + `< 1 min` CPU. Only spend `3090 Ti` hours on `llm_risk_delta` if Layer 1 clears breadth→Sharpe conversion on 500+ tickers.
4. **Prune dead layers:** drop `ProsusAI/finbert` and `10-K`/`10-Q` `llm_guidance_tone` (switch guidance extraction to `8-K` Item 2.02 if pursued separately).
5. **Keep holdout `>= 2025-11-01` locked** until `edgar_diff_v2` clears dev gates (`SR > 1.50` / `DSR > 0.95` or pre-registered relaxed equity-LS gate).

---

## 6. Addendum: Vault Boundary Purge (2026-12-28)

`evaluate_config` now nulls forward labels on the trailing `21` dev trading days (October 2025) whose 21-bar forward return crossed `2025-11-01` (`leaderboard.csv` untouched). Rescoring `lexical_only` on dev (`n_periods: 68 -> 67`): `Mean IC` `+0.0438 -> +0.0405`, `IC-IR` `+0.225 -> +0.209`, `Net SR` `+0.0506 -> -0.0186`, `Max DD` `-20.4%` (`1/3` gates; pilot `NO-GO` verdict unchanged).
