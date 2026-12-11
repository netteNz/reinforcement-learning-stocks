# Plan: Stage 3, wide feature test

Approved 2026-12-10. Asks whether price-based features predict which stocks beat their sector, using 99 tickers instead of 3. Runs on the dev machine (8 physical cores), not the Threadripper: a 99-ticker mock panel timed at ~31 s per horizon for all three models.

Everything below is fixed before any result is seen. Changing it later must be disclosed.

## Universe (`config/feature_universe.json`)

| Sector ETF | Tickers |
|---|---|
| XLK | AAPL MSFT NVDA AMD MU INTC ORCL CSCO TXN |
| VOX | GOOGL META NFLX DIS CMCSA VZ T TMUS CHTR |
| XLY | AMZN TSLA HD MCD NKE LOW SBUX BKNG TJX |
| XLP | PG KO PEP WMT COST MDLZ CL KMB MO |
| XLF | JPM BAC WFC GS MS C BLK AXP USB |
| XLV | JNJ UNH LLY PFE MRK ABT TMO AMGN BMY |
| XLE | XOM CVX COP SLB EOG PSX VLO OXY HAL |
| XLI | CAT UNP BA LMT DE UPS EMR ETN ITW |
| XLB | LIN SHW APD ECL FCX NEM NUE VMC PPG |
| XLU | NEE DUK SO D AEP EXC SRE XEL ED |
| IYR | AMT PLD CCI EQIX PSA SPG O WELL AVB |

VOX and IYR replace XLC and XLRE, which lack history back to 2015. Also fetch SPY and ^VIX. Today's large caps are survivors, so judge on cross-sectional prediction, never on portfolio return versus holding.

## Data (`scripts/fetch_universe.py`)

- Yahoo daily OHLCV, split- and dividend-adjusted, 2015-01-02 to the last completed session, one parquet per symbol in `data/universe/`. Never touch existing caches. Resumable.
- Integrity report: missing symbols, duplicate/unsorted dates, NaN or non-positive prices, dates missing vs SPY's calendar, one-day moves over 40%. A ticker that fails is dropped and reported, not patched. Fewer than 90 survivors = stop.
- Nothing personal in requests (no names or emails in headers).

## Panel (`src/feature_panel.py`)

- Align on SPY's calendar; arrays are date x ticker.
- **Set A:** the 14 features in `MARKET` (`scripts/feature_signal_test.py`), computed by the repo's own `compute_stationary_features`.
- **Set B:** A plus stock-minus-sector-ETF return over 5/20/60/120 days; sector ETF return minus SPY over 20/60 days; SPY return over 20/60 days; VIX level, 5-day change, and z-score against its trailing 252 days.
- Features at close t use data up to t. Target for horizon h in {1, 5, 20}: stock return from close t+1 to close t+1+h, minus the sector ETF's over the same bars.
- **Holdout:** the final 18 calendar months. Dev data ends early enough that no dev *label* reaches into it (last h+1 bars dropped). The loader returns dev data only unless `open_holdout=True`.

## Test (`scripts/wide_feature_test.py`)

- Models: the three in `MODELS` (ridge, logit, gbm), pooled over tickers. Expanding window, first prediction at bar 1000, refit every 63 bars, training purged by h+1 bars.
- Statistic: Spearman rank correlation across tickers on each date, averaged over dates (dates with >= 30 tickers).
- **Null:** circularly shift the target in time by the same random offset (>= 252 bars from either end) for every ticker, refit the whole walk-forward, recompute. 200 draws per cell. This keeps same-day correlation and any permanent stock-level drift in the null, so a stock that always wins does not count as a signal.
- 18 cells: 2 sets x 3 models x 3 horizons. One-sided p = (1 + #null >= real) / 201; Benjamini-Hochberg q across the 18.
- **After costs:** each day, equal-weight top fifth minus bottom fifth by prediction, sector-relative returns, held h days as h overlapping sleeves; cost `COST` per unit turnover per side. Borrow fees are not modelled.
- **Power:** plant a feature with a given per-date cross-sectional IC (0, 0.01, 0.02, 0.03) against the rank-normalized target; noise is AR(1) over time with phi = 1 - 1/h, so it is as slow-moving as the horizon. Ridge on set A plus the planted feature, 40 draws per horizon. Detected = beats the 95th percentile of that horizon's set-A ridge null.

Power is judged on significance only. The gate's IC >= 0.02 cannot be part of it: an estimate of a true 0.02 lands under 0.02 about half the time.

## Gate

A cell passes when all hold: IC >= 0.02; q < 0.10; yearly IC positive in at least two-thirds of years (years with >= 60 dates); net return after costs > 0.

- **PASS:** at least one cell passes. Then open the holdout once, for the passing cell with the lowest q (ties: higher IC). Confirmed if holdout IC >= 0.02 and net > 0. NVDA, AMD and MU are excluded from that decision because their recent bars have been examined before; report with and without.
- **FAIL:** no cell passes and power at IC 0.02 >= 80% at every horizon.
- **SMALL:** some cell has q < 0.10 but fails another part. Reported as real but not usable.
- **INCONCLUSIVE:** otherwise.

## Engineering

- `OMP_NUM_THREADS=1` and the other BLAS thread variables set before numpy is imported, in workers too. `ProcessPoolExecutor`, default workers = 7. Windows spawn: `if __name__ == "__main__"`.
- Every draw appended to a checkpoint CSV in `data/audit/wide_feature/`; rerunning resumes. Seeds derive from (cell, draw), so results do not depend on worker count.
- CLI: `--smoke` (synthetic panel, 3 draws, writes to a temp folder), `--time-one-draw`, `--draws`, `--workers`, `--open-holdout` (refuses unless the saved gate result is PASS).
- `.gitignore`: add `data/universe/`.

## Tests (`tests/test_wide_feature.py`, synthetic data only)

- Changing prices after bar t leaves features up to t unchanged, both sets; and leaves predictions up to t unchanged where no training label reaches past t.
- The target is exactly the t+1 to t+1+h return minus the sector's.
- No dev label touches a holdout bar; the loader hides holdout rows by default.
- The null shift is the same for all tickers and refits models.
- End to end: strong planted signal gives low p; pure noise does not; a stock with permanent outperformance and no timing is not significant.
- Costs lower returns; results identical for 1 and 2 workers.

## Who does what

The build subagent writes code and tests, runs `--smoke`, and runs the Yahoo download with its integrity report. It does **not** run the real test or look at any real IC. The main session reviews the code, then runs the test.
