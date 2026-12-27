# Stages 1-3: conclusions and direction (2026-12-10)

**Conclusion:** nothing tested here can time NVDA, AMD or MU better than holding them. PPO training and the search for daily price signals are closed. The project moves to **choosing a low-cost fund mix built around VTI**.

**Next task:** plan and run the three fund backtests in [Next: fund backtests](#next-fund-backtests). Nothing has been built or downloaded for them.

This updates the next steps in [the earlier state doc](session-2026-12-10-current-state.md) and `NEXT_STEPS_PLAN.md`. It also replaces the promotion tables in `CLAUDE.md` and `PROJECT_STATE.md`, which still list NVDA, AMD and MU as promoted.

## Results

| Stage | Question | Result |
|---|---|---|
| Before | Do AMD models, exit rules or the existing features beat holding? | No: AMD models and exits lost to holding, and the features showed no usable return signal |
| 1 | Were past results measured against the right yardstick? | No. Fixed, and NVDA and MU set to `production_ready: false` |
| 2 | Does holding less in volatile periods help? | **DROP** |
| 3 | Do price features predict which stocks beat their sector? | **INCONCLUSIVE**, 0 of 18 cells passed; not worth pursuing |

## Stage 1: yardstick and promotions

Exit backtests used fixed May numbers, and "alpha" meant return minus QQQ. Both hid the fact that simply holding the stock did as well. Backtests now compute the stock's own buy-and-hold.

**Buy-and-hold, 2024-11-21 to 2026-08-26, $10,000:**

| Ticker | Sharpe | Return | Max drawdown |
|---|---|---|---|
| NVDA | 0.744 | +49.7% | -36.7% |
| AMD | 1.415 | +245.3% | -45.6% |
| MU | 2.075 | +805.3% | -40.7% |

**Promotion review ($1,000, the models' training balance; Sharpe):**

| Ticker | Ensemble, old path | Ensemble, realistic path | Buy-and-hold | Bars long (old path) | Verdict |
|---|---|---|---|---|---|
| NVDA | 2.001 | 0.893 | 0.744 | 47% | NOT VALIDATED |
| MU | 1.988 | 2.075 | 2.073 | 99% | DEMOTE: it is just holding |

- The ensembles are picked by validation Sharpe. Realistic-path scores for these models are indicative only, because their inputs change.
- **Why NVDA's 2.0 is not skill:** on the old path, a $1,000 balance and a 10% weight step blocked purchases above about $100 a share. An always-long agent with no model scores 1.461 there.
- NVDA does beat holding on the realistic path (0.893 vs 0.744), but three of its four models lose to it individually.
- The "NOT VALIDATED if orders were blocked" rule was added after the first review run. The script's summary says so.
- Ten leaderboard rows did not reproduce (NVDA 37-42; MU 121, 123, 124, 139). Cause unknown.

## Stage 2: volatility sizing

The rule holds `min(1, target volatility / forecast volatility)`. It was chosen from 12 variants on NVDA/AMD/MU, then tested once on 10 other tickers against a constant position of the same average size. Passing either criterion was enough.

| Criterion | Needed | Got | Met? |
|---|---|---|---|
| Sharpe difference, 95% interval | above 0 | -0.0095 [-0.108, +0.088] | No |
| Median max drawdown | at least 25% smaller, Sharpe no worse | 10% smaller (-44.9% vs -49.9%) | No |

The features do predict volatility. That did not turn into better returns.

## Stage 3: wide feature test

98 stocks, 3 models, 2 feature sets and 3 horizons, with 200 refitted nulls per cell. Dev data ends 2025-06-09.

| Horizon | Best IC (needed 0.02) | Lowest q (needed < 0.10) | Best net bp/day | Detects a planted IC of 0.02 (needed 80%) |
|---|---|---|---|---|
| 1 day | 0.0050 | 0.313 | -21.7 | 100% |
| 5 days | 0.0026 | 0.959 | -3.2 | 22.5% |
| 20 days | 0.0129 | 0.959 | +0.7 | 17.5% |

- **1 and 5 days are closed on cost.** Even a planted IC of 0.03 lost money after costs (about -19 and -2 bp/day).
- **20 days is unproven either way.** Settling it needs roughly four times as much independent data. More large caps would add little because they move together.
- The positive 20-day net is not evidence of timing, and it leaves out borrow fees and sector-hedge trades.
- The power rates are approximate: all 40 draws share one price history, and the cutoff was easier than the gate's.
- **The 18-month holdout is still sealed.** The gate did not pass, so do not open it. The `--open-holdout` path has never been run.

**Why news (Stage 4) was dropped:** the user pointed out that more inputs would probably give the same inconclusive answer. The limit is independent data, and news on the same stocks adds none. Going from 14 to 25 features moved the best IC by less than 0.001 at every horizon. This does not prove news has no signal.

## Decisions

| Decision | Status |
|---|---|
| NVDA and MU not production ready | Approved and committed |
| PPO training closed | In effect: the plan opened it only on a Stage 3 pass |
| News dropped | User rejected adding more information |
| Look at VTI-style funds | User's choice |
| Run the three fund backtests | User replied "Let's do this" to the proposal, then asked for this document. Not started |

## Fund research

Web research from search summaries, not full papers. Sources are listed at the end.

| Option | Evidence | Verdict |
|---|---|---|
| VTI + VXUS, or VT alone | Broad and cheap (0.03-0.06% a year). VT is about 62% US | **Core** |
| Add BND | Bond forecasts are close to stocks; bonds fell 13% in 2022 | **Backtest the mix** |
| 200-day trend rule | Can cut drawdowns, but a 155-year study found no significant edge in its later half | **Backtest, expect a fail** |
| Factor funds | +2.77% a year vs the market before ETF listing, -0.44% after | Skip |
| Volatility sizing | No consistent gain across 103 strategies; failed Stage 2. One multifactor version worked | Skip |
| Published stock-picking signals | About 0.04% a month for the average one, after costs and publication effects | Skip |

**Vanguard 10-year forecasts (2026-09-30; yearly, before inflation, taxes and fees):**

| Asset | Fund | Fee | Forecast |
|---|---|---|---|
| US stocks | VTI | 0.03% | 4.8-6.8% |
| International stocks | VXUS | 0.05% | Developed 5.3-7.3%, emerging 3.7-5.7% |
| US bonds | BND | 0.03% | 5.1-6.1% |

US stocks and bonds are 0.2 points apart at the midpoint, so **the stock/bond mix is the main decision**. These forecasts are rough: US stocks were 4.2-6.2% a quarter earlier.

For scale, the S&P 500 fell 55% in 2007-09 and took until August 2012 to recover. In 2022 a 60/40 mix fell 15.8% against 18.2% for stocks.

## Next: fund backtests

| Test | Compared with | Pass rule (set before seeing data) |
|---|---|---|
| Stock/bond mixes, 100/0 to 40/60 | 100% VTI | None: shows return against worst loss so the user can choose |
| 0-40% international | 100% VTI | Higher Sharpe in at least two-thirds of 10-year windows |
| 200-day trend rule | 100% VTI | Max drawdown at least 25% smaller **and** after-tax return within 1 point a year |

**Data:** Yahoo history. Extend it with the older mutual fund versions, which need checking: VTSMX for VTI, VGTSX for VXUS, VBMFX for BND. Store it under `data/universe/` or a new git-ignored folder, never over existing caches.

**Tooling:** the RL environment is the wrong tool. `bt` (MIT) was the suggested library but is not installed. Plain pandas may be enough for three tests; justify any new dependency first.

**Settle in the plan:**

| Question | Default if unanswered |
|---|---|
| Largest drop the user could sit through without selling | Ask; it sets the mix. Until then, show every mix |
| Time horizon | 10+ years |
| Account type and tax rates | Taxable US account; rates not chosen |
| Rebalancing | Once a year |
| Exact trend rule (fund, check frequency, where cash sits) | Not chosen. Fix before running |

**Known weakness:** history back to the 1990s holds only about three non-overlapping 10-year windows, so the international test is weak evidence whichever way it goes.

## Repo state

Branch `feature/vol-sizing-baselines`, 15 commits ahead of local `main`, **never pushed**, no PR. It builds on `feature/realistic-execution-sweep-flags`, which is pushed but not merged. Last test run: 150 passed, 1 skipped (before the commits below).

| Commit | Contents |
|---|---|
| `fc149c7` | Computed buy-and-hold baselines |
| `952aced` | Promotion review |
| `95506da` | NVDA and MU un-promoted |
| `f22930a` | Volatility sizing test |
| `581608a` | Stage 3 test code |
| `9476e97` | Notes and plans |
| `aca2ca7` | Stage 3 results |

| What | Path |
|---|---|
| Stage 1 results | `data/audit/promotion_review/summary.md` |
| Stage 2 results | `data/audit/vol_sizing/summary.md` |
| Stage 3 results | `data/audit/wide_feature/` (`cells.csv`, `power.csv`, `gate.json`) |
| Plans, with the rules set in advance | `.claude/plans/vol-sizing-and-baselines.md`, `.claude/plans/stage3-wide-feature-test.md` |

## Known issues, not fixed

None blocks the fund work.

- **Exit backtests for NVDA and MU are unreliable.** `_pick_market_cols` and `_fit_obs` in `scripts/backtest_exit_rules.py` feed the models the wrong inputs (NVDA expects 18 and gets 23; MU expects 19 and gets 27).
- **`production_ready: false` only warns.** `src/trading_agent.py` still loads the model.
- **AMZN and GOOGL are still `production_ready: true`** and have not been reviewed.
- Promotion tables in `CLAUDE.md` and `PROJECT_STATE.md` are out of date.

## Resume in a new session

```text
Read sessions/session-2026-12-10-s1-s3-conclusions.md, then plan the three fund backtests.
```

Then get sign-off on the plan before building, as the global `CLAUDE.md` requires. Commit, push or open a PR only when asked.

## Sources

- Funds: [VTI](https://advisors.vanguard.com/investments/products/vti/vanguard-morningstar-total-stock-market-etf), [VXUS](https://advisors.vanguard.com/investments/products/vxus/vanguard-total-international-stock-etf), [VT](https://advisors.vanguard.com/investments/products/vt/vanguard-total-world-stock-etf), [BND](https://advisors.vanguard.com/investments/products/bnd/vanguard-total-bond-market-etf), [VT's US share](https://www.fool.com/coverage/etfs/2026/07/18/which-vanguard-global-etf-is-the-better-buy-in-2026-vt-or-vxus/)
- [Vanguard forecasts](https://corporate.vanguard.com/content/corporatesite/us/en/corp/vemo/vemo-return-forecasts.html)
- [Vanguard on rebalancing](https://corporate.vanguard.com/content/dam/corp/research/pdf/rational_rebalancing_analytical_approach_to_multiasset_portfolio_rebalancing.pdf)
- [Factor funds: The Smart Beta Mirage](https://cambridge.org/core/journals/journal-of-financial-and-quantitative-analysis/article/smart-beta-mirage/35CA1CEA091A485DDA960BB2D9930BC9)
- [Stock-picking signals: Chen and Velikov](https://www.cambridge.org/core/journals/journal-of-financial-and-quantitative-analysis/article/zeroing-in-on-the-expected-returns-of-anomalies/945133D5A3ECEEAF466AEE91551FD225)
- [Trend rules: Zakamulin](https://papers.ssrn.com/abstract=2677212)
- Volatility sizing: [Cederburg et al.](https://www.lehigh.edu/~xuy219/research/COWY.pdf), [DeMiguel et al. (the exception)](https://lbsresearch.london.edu/id/eprint/3716)
- [Past losses: Trefis](https://www.trefis.com/articles/623139/is-your-retirement-portfolio-built-for-2008-or-for-2022/2026-11-07)
- [Backtesting libraries](https://reamerlabs.com/blog/best-python-backtesting-library)
