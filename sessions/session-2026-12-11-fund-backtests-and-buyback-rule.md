# Fund backtests and the buy-back rule (2026-12-11)

**Conclusion:** holding a low-cost US stock and bond mix is the result that stands. International stocks failed their test. The 200-day trend rule passed narrowly in the US but looks weak abroad. The `halfway` buy-back rule passed on old US data and then failed on seven foreign markets, so it is parked.

**Next task:** brainstorm what to do next (see [Open questions](#open-questions-for-the-brainstorm)). Nothing further has been started.

Follows [the Stages 1-3 conclusions](session-2026-12-10-s1-s3-conclusions.md). Nothing from this session is committed; all new files are untracked on `feature/vol-sizing-baselines`.

## Assumptions used

- Taxable account, Florida (no state tax), 24% ordinary / 15% long-term federal.
- Largest tolerable drop about 35%; horizon 10+ years.
- 2 bp cost per switch; yearly December rebalance for mixes.
- All rules and pass criteria were fixed before each run; each unseen data set was opened once.

## 1. The three fund backtests

Data to 2026-11-30. Report: `data/audit/fund_backtests/summary.md`.

**Stock/bond mixes (VTI/BND with older funds spliced in, from 1992-04):**

| Mix (stocks/bonds) | Yearly return | Max drop |
|---|---|---|
| 100/0 | 10.65% | -55.5% |
| 80/20 | 9.66% | -45.3% |
| 70/30 | 9.12% | -39.8% |
| **60/40** | **8.54%** (7.91% after tax on distributions) | **-34.0%** |
| 50/50 | 7.93% | -27.9% |

60/40 is the most stock-heavy mix that stays within a 35% drop.

**International (20% VXUS, from 1996-04): FAIL.** The blend beat 100% US in 31.9% of rolling 10-year windows (needed 66.7%) and lost all three separate decades.

**200-day trend rule on US stocks (month-end check, from 1993-03): narrow PASS.**

| | After-tax yearly return | Max drop |
|---|---|---|
| Trend rule | 8.85% (needed 8.82%) | -23.5% |
| Hold | 9.82% | -55.6% |

It fails the return test at higher tax rates (32% and up) and with a daily check. It won in 1993-2009 and lost in 2010-2026.

## 2. The `halfway` buy-back rule

Idea: after the trend rule sells, buy back once the market has regained half its fall, instead of waiting for the 200-day average. Report: `data/audit/reentry/summary.md`.

| Data | `halfway` after tax | Plain rule after tax | Max drop `halfway` / plain | Result |
|---|---|---|---|---|
| US 1993-2026 (seen, used to pick the rule) | 8.89% | 8.85% | -37.9% / -23.5% | candidate |
| US 1927-1993 (unseen) | 8.58% | 7.65% | -60.6% / -59.0% | **PASS** |
| 7 foreign markets, 1978-2026 (unseen) | see below | | | **FAIL** |

**Foreign markets** (`data/audit/reentry_foreign/summary.md`, `recommendation.md`): 1 win of 7 (needed 5); mean gain +0.14 points a year (needed +0.30).

| Market | `halfway` minus plain | Max drop `halfway` / plain / hold |
|---|---|---|
| Japan | +0.03 pts | -40.6% / -42.8% / -81.9% |
| Canada | +0.18 pts | -32.7% / -32.1% / -50.0% |
| UK | +0.21 pts | -34.1% / -43.9% / -52.6% |
| Australia | +0.60 pts | -49.1% / -49.1% / -54.6% |
| Hong Kong | +0.23 pts | -50.3% / -51.1% / -65.2% |
| Germany | +0.26 pts | -38.0% / -37.3% / -72.7% |
| France | -0.54 pts | -42.9% / -33.9% / -65.3% |

The gain exists only in US data before 1993. Every per-market bootstrap interval spans zero.

**Side finding:** abroad, the plain trend rule returned less than holding after tax in 5 of 7 markets and cut the worst loss by 25% in only 4 of 7. Six of these indexes exclude dividends, so the true gap in favour of holding is wider.

## Open questions for the brainstorm

1. **Is the trend rule worth using at all?** It passed in the US by 0.03 points and looks poor abroad. The alternative for limiting drops is a plain 60/40 mix (-34.0%, no switching, no short-term tax).
2. **The agreed next step after a `halfway` fail** was a freshly designed recovery-buying approach. All data sets have now been opened (US 1927-2026, seven foreign markets), so a new design has no clean test left. Claude's view: do not pursue it.
3. **Trend rule on the stock part of a mix** (seen data only, pre-tax): 60/40 with the plain rule on stocks gave 8.07% a year with a -14.4% max drop, against 8.39% and -34.0% held. Not yet tested after tax or on unseen data.
4. **Housekeeping, not done:** commit this work on a new branch; update the stale promotion tables in `CLAUDE.md` and `PROJECT_STATE.md`.

## Files

| Area | Files |
|---|---|
| Plans | `.claude/plans/fund-backtests.md`, `reentry-rule-test.md`, `reentry-foreign-test.md` |
| Code | `src/fund_backtest.py`; `scripts/fund_backtests.py`, `reentry_test.py`, `reentry_foreign.py`; `scripts/fetch_funds.py`, `fetch_french.py`, `fetch_foreign.py` |
| Tests | `tests/test_fund_backtest.py`, `test_reentry.py`, `test_reentry_foreign.py` (suite: 245 passed, 1 skipped) |
| Results | `data/audit/fund_backtests/`, `data/audit/reentry/`, `data/audit/reentry_foreign/` |
| Data (git-ignored) | `data/funds/`, `data/funds/foreign/` |
