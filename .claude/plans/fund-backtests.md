# Plan: three fund backtests (stock/bond mix, international, 200-day trend)

## Context

Stages 1-3 closed stock timing and PPO (`sessions/session-2026-12-10-s1-s3-conclusions.md`). The project now chooses a low-cost fund mix built around VTI. Three backtests were agreed, with pass rules set before any data was seen. Nothing is built or downloaded yet.

Outcome: one report, `data/audit/fund_backtests/summary.md`, with a return-against-worst-loss table for the stock/bond mixes, a pass/fail on adding international, and a pass/fail on the 200-day trend rule.

## Decisions fixed before the run

| Item | Value | Source |
|---|---|---|
| Largest tolerable drop | about 35%; the report highlights the most stock-heavy mix whose worst loss stayed within it | User, 2026-12-10 |
| Trend rule | month-end check | User |
| International weight that decides pass/fail | 20% (10/30/40% reported only) | User |
| State tax | 0 (Florida) | User |
| Federal rates | **24% ordinary, 15% long-term gains and qualified dividends.** The user's income is about $125k a year (salary plus vesting RSUs), roughly $109k taxable if single: just inside 24%, or 22% with 401(k) contributions or a joint return. Filing status was not stated. 22/15, 32/15 and 35/18.8 are reported as sensitivities and do not decide the result | Assumption, approved 2026-12-10 |
| Horizon, rebalancing | 10+ years; once a year, on the last trading day of December | Session doc defaults |
| Tooling | plain pandas/numpy, no new dependency (`bt` not needed for three tests) | Session doc |

## Data (checked on 2026-12-10, nothing saved)

| Asset | ETF, from | Older fund, from | Overlap: monthly correlation | Overlap: yearly return, ETF vs fund |
|---|---|---|---|---|
| US stocks | VTI, 2001-06-15 | VTSMX, 1992-04-27 | 0.9987 | 9.36% vs 9.37% |
| International | VXUS, 2011-01-28 | VGTSX, 1996-04-29 | 0.9975 | 5.99% vs 6.13% |
| US bonds | BND, 2007-04-10 | VBMFX, 1986-12-11 | 0.9856 | 2.94% vs 2.84% |
| Cash | `^IRX` (3-month T-bill yield), 1960 | | | |

- Each asset is one spliced total-return series: the older fund before the ETF's first day, the ETF from then on.
- Usable history: stock/bond and trend tests from 1992-04-27, international from 1996-04-29. All tests end at the last complete month.
- BND's daily correlation with VBMFX is only 0.83 (ETF market price against fund NAV), so nothing is judged on daily bond returns.
- Yahoo's `Capital Gains` column is empty for all six funds. Capital-gain payouts appear to be folded into `Dividends` (see Verified before planning).

## Files

| File | Purpose |
|---|---|
| `scripts/fetch_funds.py` (new) | Download the 7 symbols to `data/funds/{SYM}.parquet` with `auto_adjust=False, actions=True` (keeps `Close`, `Adj Close`, `Dividends`). Resumable, modelled on `scripts/fetch_universe.py` (`download`, `check_symbol`). Writes `_integrity.json` and the overlap table above |
| `src/fund_backtest.py` (new) | Pure functions, no network, no RL environment |
| `scripts/fund_backtests.py` (new) | Runs the three tests, writes `data/audit/fund_backtests/` (`mixes.csv`, `international_windows.csv`, `trend.csv`, `summary.md`) |
| `tests/test_fund_backtest.py` (new) | Synthetic-data tests only |
| `.gitignore` | Add `data/funds/` |

`data/universe/` and every existing cache are left untouched.

**Stop rule for the splice:** if any pair's monthly correlation is below 0.98 or the yearly return gap is above 0.3 points when the script recomputes them, stop and report instead of running the tests.

## `src/fund_backtest.py`

- `splice_total_return(etf, fund) -> pd.Series`: daily total returns from `Adj Close`.
- `cash_returns(irx) -> pd.Series`: yesterday's yield, forward-filled, as `(1 + y/100) ** (1/252) - 1`.
- `simulate_mix(returns, weights, cost_bps=2.0)`: weights drift daily and reset on the last trading day of each December; cost charged on turnover.
- `metrics(equity, cash)`: yearly return, volatility, Sharpe over T-bills from **monthly** returns, max drawdown, longest time under a previous high, worst calendar year, worst 12 months.
- `rolling_window_sharpes(monthly_a, monthly_b, cash, years=10)`: one window per month-end start.
- `trend_positions(index, window=200)`: at each month's last trading day, in if the spliced total-return index is above its 200-day average, else out; the position changes at the **next** day's close.
- `simulate_taxable(...)`: applies the position series with taxes (rules under Test 3).
- Reuse: `block_bootstrap_sharpe_diff` from `src/vol_sizing.py` for the non-deciding interval in Test 2, called as `{"x": a}, {"x": b}` with `block=6` on aligned monthly returns net of T-bills.

## Test 1: stock/bond mixes (no pass rule)

- Mixes 100/0, 90/10, 80/20, 70/30, 60/40, 50/50, 40/60 of US stocks/US bonds, 1992-04-27 onward, against 100% VTI.
- Table per mix: yearly return, yearly return after tax on distributions (15% stock dividends, 24% bond interest), volatility, Sharpe, max drawdown, longest time under water, worst calendar year, and the loss in 2000-02, 2007-09, 2020 and 2022.
- The report marks the most stock-heavy mix with max drawdown within 35%.
- Stated in the report: returns are before inflation; rebalancing gains are not taxed in this table; drawdowns use daily closes.

## Test 2: international

- 0/10/20/30/40% international, rest US stocks, yearly rebalance, 1996-04-29 onward.
- Sharpe from monthly returns: international funds price at a different hour, which makes daily correlation look lower than it is and would flatter the blend.
- **Pass:** the 20% blend has a higher Sharpe than 100% US in at least two-thirds of rolling 10-year windows (one window per month-end start, about 245 windows).
- Reported, not deciding: the other three weights; the three non-overlapping windows; a block-bootstrap interval on the full-period Sharpe difference.
- The report repeats the known weakness: about three independent windows, so the result is weak evidence either way.

## Test 3: 200-day trend rule

- Signal and timing as in `trend_positions`. In: 100% US stocks. Out: T-bills. 2 bp cost per switch. Both sides start on the first day the 200-day average exists (early 1993).
- Taxes, both sides, paid when incurred:
  - Stock dividends 15%, T-bill interest 24%.
  - On each exit, gain = proceeds minus cost basis. Held more than 365 days since entry: 15%. Otherwise 24%. Reinvested dividends join the same lot.
  - Losses carry forward against later gains; no offset against ordinary income.
  - At the end both sides are sold and taxed at 15% (or 24% if the trend side entered within the year).
- **Pass:** max drawdown at least 25% smaller than 100% VTI (after-tax daily equity, before the final sale) **and** after-tax yearly return, after the final sale, within 1 point of VTI's.
- Reported, not deciding: the other three tax-rate pairs; a daily-check version; first and second half of the period; number of switches and share of gains taxed as short-term.

## Tests (`tests/test_fund_backtest.py`, no network)

- Splice takes the fund before the ETF's first date and the ETF from it.
- A constant 5% `^IRX` compounds to about 5% a year.
- A mix of two identical assets equals the asset; weights return to target after the December rebalance; zero cost and 100% weight reproduce the asset.
- Changing prices after day t leaves trend positions up to t+1 unchanged.
- A hand-worked two-trade example (one short-term gain, one long-term, one carried loss) gives the expected tax.
- Rolling-window count and alignment on a synthetic monthly series.

## Build and order

1. Fetch and integrity report; check the splice stop rule.
2. Build `src/fund_backtest.py` and its tests on synthetic data. Delegated to one `general-purpose` subagent (`model: opus`) with the plan path, as sign-off allows.
3. Run `scripts/fund_backtests.py` on real data. There are no parameters to tune, so a rerun after a bug fix is not a second look; any fix after the first real run is listed in `summary.md`.
4. Review the diff, run the tests, report results in tables.

Approved 2026-12-10. Work stays uncommitted on the current branch (`feature/vol-sizing-baselines`, unpushed); commit, branch or push only when asked.

## Verification

```text
.venv/Scripts/python scripts/fetch_funds.py
.venv/Scripts/python -m pytest tests/test_fund_backtest.py -v
.venv/Scripts/python -m pytest tests/ -v
.venv/Scripts/python scripts/fund_backtests.py
```

Sanity checks on the output, against figures already in the session doc:

- 100% VTI loses about 55% in 2007-09 (S&P 500 figure) and about 18-20% in 2022.
- 60/40 loses about 16% in 2022.
- `git status` shows nothing under `data/funds/`.

## Verified before planning (Explore pass, 2026-12-10)

What changed the plan:

- **Drop today's row.** On 2026-12-10 the mutual funds showed a 0.0% return (NAV not yet published) while the ETFs showed a partial day. The fetch uses an exclusive `end=today`, as `fetch_universe.py` does. The overlap figures in the Data table included that row; the fetch script recomputes them and the stop rule applies to the recomputed values.
- **Distributions are usable for tax.** Total return rebuilt from `Close` + `Dividends` matches `Adj Close` to within 0.03 points a year for all five funds. Capital-gain distributions appear to be folded into `Dividends` (VTSMX's December payouts of 1.0-1.7% in 1996-97; VBMFX's extra mid-December rows). Consequence: for stocks they are taxed at 15% either way; for bonds the model taxes them at 24%, which slightly overstates bond tax. The report says so.
- **VBMFX has missing distributions in 2025-26** (none in August 2025, none after 2026-10-30). It does not matter: BND replaces it from 2007.
- **`^IRX`** is in yearly percent and matches known T-bill yields on four check dates. Seven values are slightly negative (lowest -0.105 in March 2020); they are used as they are, with no floor. Six stock-market days have no value (bond holidays) and are forward-filled.
- **Calendars agree exactly** between the older funds, BND and VTI. The only long gap is the 2001-09-11 closure. The large one-day moves (2008-10-13, March 2020, 1987-10-22) are real market days.
- **No existing metric helper fits.** None takes a T-bill rate or computes a compound yearly return, `src/buyhold_benchmark.py`'s drawdown is wrong, and `src/baselines.py` and `src/signal_analytics.py` import `TradingEnv`. `src/fund_backtest.py` gets its own Sharpe, yearly-return and drawdown functions.
- **`block_bootstrap_sharpe_diff` works for one pair** as `{"x": a}, {"x": b}`. Pass monthly returns already net of T-bills and aligned to one index; use `block=6` (months) instead of the daily default of 21.
- **Git:** `summary.md` and the CSVs under `data/audit/fund_backtests/` are not ignored (the `*_SUMMARY.md` pattern needs an underscore), so they are tracked like the vol-sizing results. `data/funds/` is not ignored until the new line is added.
- **Environment:** pyarrow 23.0.1 is installed; no lint or pytest config exists; tests never touch the network and use synthetic data, which this plan follows. Scripts import `src` through `sys.path.insert(0, str(ROOT))` and write `summary.md` with a local table helper (`_md` in `scripts/vol_sizing_test.py:230`), which the new runner copies.

Not verified: whether VXUS's dividend history is complete (one 2026 payout looked small). It affects Test 2's return by at most a few hundredths of a point and no tax figure, since Test 2 is before tax.
