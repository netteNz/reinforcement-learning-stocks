# Forward Paper Test: Hyperliquid Carry (Binance Signal)

Pre-registered 2026-12-28, before any book was scored. Paper only: `production_ready: false`, no orders, wallets or keys.

## Frozen
- **Trial:** `b30_hedged_t3_vt15`. **Rule version:** `hl_elig_30d_1m_v2`.
- **Costs (round trip):** 10 bp (2.5 fee + 2.5 spread) and 19 bp (4.5 + 5.0).
- **Start:** the first book logged with a price list (`prices_at_utc` and `hl_marks`).
- **Any rule change** (signal, eligibility, weights, scoring or exclusions) restarts the test under a new `rule_version`.

## Running it
`python scripts/run_daily_carry.py`, by hand, so gaps are expected. The log is append-only and the first write for a book date wins; a rerun cannot improve its prices.

## Usable books
A logged book is used only if it has the trial and rule version above, `eligibility_verified: true`, both price fields, and `0 <= prices_at_utc - (book date + 1 day) <= 48h`.
- Over 24h is flagged late and still used.
- `prices_at_utc` must increase with book date. An older book backfilled after a newer one is excluded.
- Every excluded entry is listed with its reason.

Marks are fetched after all signal data has been downloaded, so no book is entered at a price from before its signal existed.

## Scoring (`scripts/score_paper_log.py`)
- **Executable P&L (the result):** enter at book i's logged marks at t_i, hold to the next usable book at t_{i+1}. A missed day means the old book is held longer.
  - `price = sum(w_i * (mark_{i+1} / mark_i - 1))`
  - `funding = sum(w_i * sum of hourly Hyperliquid rates with t_i < stamp <= t_{i+1})`; longs pay positive funding.
  - `turnover_i = sum |w_i - w_{i-1}|` over all coins in either book; the first book starts from zero.
  - `net = price - funding - turnover_i * (fee + spread) / 1e4`
- Weights are the logged targets, BTC hedge included. Weight drift between books is ignored, as in the backtest.
- The last book is open and unscored. No exit cost is charged for it.
- **Model P&L (comparison):** same weights and costs, Hyperliquid close(D) to close(D+1), funding in (D+1 00:00, D+2 00:00]. **Delay cost** = executable - model, only for periods without a missed day.
- **Fail closed:** a held coin with a missing mark, close or funding hour stops the scoring. Nothing is counted as zero.
- **Delisted coin:** a held coin that Hyperliquid delists has no exit mark, so scoring stops. Its exit price is then Hyperliquid's published settlement price, recorded here with its source before scoring resumes. This does not restart the test.
- Equity starts at 1.0, which counts as a drawdown peak.

## Checkpoints
- **30 scored periods:** operations check only (gaps, late books, delay cost, fail-closed events). A time-weighted Sharpe is printed from here on and is not decisive.
- **90 scored periods:** compare with the 1-day-late backtest (`REPORT.md` section 8).

## Stop and promotion
- **Stop** if executable drawdown at **19 bp** reaches **-25%** or worse. The 1-day-late dev backtest itself just crossed this (-25.2%), so a stop means "as bad as the worst of the conservative backtest", not proof that the edge is gone.
  - *Note, 2026-12-29:* that backtest was corrected (`REPORT.md` section 9) and its worst drop is now -26.0%. The stop stays at -25%, and no rule changed.
- **No promotion on Sharpe alone.** At a true Sharpe near 1, a full year gives a t-statistic of only about 1.
