# Current State: 2026-12-10

**Summary:** there is no evidence that this project can time trades in NVDA, AMD or MU. AMD models lose to buying and holding, exit rules do not help, and the current features show no usable signal for predicting returns. Stop PPO sweeps on this feature set. The next candidate is volatility-based position sizing.

Branch: `feature/realistic-execution-sweep-flags`, pushed through `d22f275`, no PR. Tests before the first commit on 2026-12-10: 102 passed, 1 skipped.

This supersedes the next steps in [the 2026-08-08 handoff](session-2026-08-08-data-refresh-and-amd-collapse-fix.md) and the promotion tables in `CLAUDE.md` and `PROJECT_STATE.md`.

## Findings

### 1. No AMD model beats buy-and-hold

20 runs: 4 reward settings x 5 seeds, 60k timesteps, realistic execution, $10k start. The test period is 2024-11-21 to 2026-08-26. Holding AMD over it gives **Sharpe 1.415**, +245% return, -46% max drawdown.

| Cell | Action bonus | Reward sees cost | Median test Sharpe | Always-long seeds |
|---|---|---|---|---|
| A | 0.02 | No | 0.54 | 13, 21 |
| B | 0.0 | No | 0.89 | 13, 21 |
| C | 0.02 | Yes | 0.82 | 13, 21 |
| D | 0.0 | Yes | 1.18 | 21, 42 |

- Eight runs are effectively buy-and-hold (long >95% of test bars). Of the other 12, the best scores 1.18, or 1.18 with costs added back. That run made a single mid-test purchase.
- Those 12 rank between the 15th and 72nd percentile (median 43rd) against their own holding pattern shifted to other dates. That is what no timing skill looks like.
- Policy entropy ends at 0.65-0.69, where 0.693 is fully random. This covers cells A and C only: telemetry folders are keyed by seed, so the second bonus value overwrote the first.
- More training is unlikely to help. The stopped August 400k run converged to 94-99% long, though on the old execution path.

### 2. Exit rules do not rescue AMD

Tested on an always-long model. Validation picked the 8% trailing stop:

| AMD test period | Sharpe | Return | Max drawdown |
|---|---|---|---|
| Hold | **1.415** | **+245%** | -45.6% |
| 8% trailing stop | 0.992 | +99% | -45.3% |

- Turning market impact on changed cost by about one cent at $10k. Its coefficients are uncalibrated.
- The model usually bought back two bars after each exit, so this rules out stops with quick re-entry. A stop with a real re-entry rule is untested.
- The August AMD result (seed 7 + `trailing_10pct`, Sharpe 1.559) used the old execution path. Do not promote on it.

### 3. The features do not predict returns

Walk-forward test: 3 simple models, 1/5/20-day returns, about 1,900 out-of-sample days per ticker.

| Check | Result |
|---|---|
| Model predictions better than chance (p < 0.05) | 0 of 81 |
| Trading the predictions beats holding, after costs | 0 of 81 |
| Single features that predict returns | 1 of 126 at p < 0.05; 0 after multiple-test correction |

- A signal with 0.10 correlation would have been found. One at 0.05 could be missed: the single-feature check caught 51-71% of those.
- The model tests are weak at 5 and 20 days, so the result there rests on the single-feature check.
- **Features do predict volatility:** ATR alone correlates 0.20 (NVDA), 0.10 (AMD) and 0.26 (MU) with the size of the next 5-day move.
- **News inputs are effectively empty:** 2 days with news for NVDA, 1 for AMD and 3 for MU, out of 2,929.

## Production status

From `staging/models/ensemble_config.json`, which was not changed:

| Ticker | `production_ready` | Note |
|---|---|---|
| NVDA | true | Metrics predate realistic execution |
| MU | **true** | Config notes a 100% trade rate, meaning long on every bar |
| AMD | false | `CLAUDE.md` still says promoted |
| AMZN, GOOGL | true | Not examined |
| AAPL | "monitor" | Not examined |

**Review the NVDA and MU promotions.** Their results come from the old execution path, and "alpha" in the gates means return minus QQQ, not minus holding the stock. A model that just holds a strong stock can pass that gate.

## What changed in the code

- **Realistic execution** (`src/trading_env.py`, off by default): trades only when the model changes its mind. The old path re-traded on share rounding, 185 trades at $1k for an always-long NVDA agent versus 1. All results before this sweep used the old path.
- **Entry deadlock fixed**, on the realistic path: an order too small to buy one share no longer blocks later entries.
- **Market impact** (`src/market_impact.py`): off by default in training, **on by default** in `scripts/backtest_exit_rules.py`.
- **Sweep flags:** `--realistic-execution`, `--rebalance-band`, `--initial-balance`. The leaderboard now records executed trades and cost paid.
- **Feature test:** `scripts/feature_signal_test.py`, about one minute to run.

Models trained on the old path should not be scored with realistic execution on: their inputs change.

## Known issues

- `backtest_exit_rules.py` compares against hardcoded May baselines. AMD's is 0.986, so its "PASS" on Sharpe is meaningless.
- `experiments.py` can overwrite `models/sac_trading_bot_{TICKER}.zip` and has no off switch. `--promote-min-test-actionable 2.0` blocks it.
- `test_trade_rate` is the share of bars spent long, not trades made. `test_benchmark_sharpe_ratio` is QQQ, not the stock.
- The leaderboard lookup by run label and seed is ambiguous when one label covers several settings. It takes the last match.
- `src/dashboard/pages/experiments.py` builds its own arguments and lacks several flags, including the new ones.

## Next steps

1. **Volatility-based sizing:** stay long, hold less when predicted volatility is high. No RL. Compare with buy-and-hold at the same average exposure; success means a better Sharpe or a clearly smaller drawdown.
2. **Review the NVDA and MU promotions** (above).
3. **Replace the hardcoded backtest baselines** with the stock's own buy-and-hold.
4. **For return prediction, get new data:** earnings dates, sector-relative strength, or real news history. Each must pass the feature test before any PPO training.

## Where things are

| What | Path |
|---|---|
| Sweep results and models | `data/sweeps/amd-netcost-1209/` |
| Exit backtests | `data/sweeps/amd-netcost-1209/exit_backtest/` |
| Feature test results | `data/audit/feature_signal/` |
| Sweep plan | `.claude/plans/amd-netcost-sweep.md` |

Not saved in the repo: the timing-percentile replay and the recent-window and planted-signal checks were one-off scripts.

```powershell
.venv\Scripts\python -m pytest tests/ -q
.venv\Scripts\python scripts/feature_signal_test.py
```
