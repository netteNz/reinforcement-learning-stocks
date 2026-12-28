# Merge the open PRs, then start a real forward paper test

## Context
The Hyperliquid carry book (Binance signal, Hyperliquid execution) shows **+1.318 net Sharpe** in backtest, but the result is post-hoc. `experiments/hyperliquid_carry_v1/REPORT.md` says only forward tracking or unseen data can confirm it. Today `scripts/live_carry_snapshot.py` writes a paper log, but nothing scores it.

Planning also turned up a flaw in the headline number. The backtest trades at the UTC close, but Binance published that day's files **8-11 hours later** on each of the last five days. I reran the dev backtest with a delay (holdout untouched):

| Trade timing | Net Sharpe, 10 bp | Net Sharpe, 19 bp | Max drawdown, 10 bp |
|---|---:|---:|---:|
| At the close (reported) | 1.318 | 1.063 | -14.4% |
| 1 day late | 1.066 | 0.814 | -23.6% |
| 2 days late | 0.930 | 0.678 | -24.4% |

The real delay is under a day, so the 1-day row is a conservative benchmark. The edge survives but is smaller, and drawdowns are larger.

**Outcome:** one daily command that records the book, scores it at prices available when it ran, and copies it to the Pi. It stays paper only, with `production_ready: false`.

**Your decisions:** forward test next; run by hand; review the first Pi sync, then sync automatically on each run.

## Step 1: Merge (approving this plan is the go for all three)
1. Squash-merge **#9** (`62a11ec`).
2. Confirm **#12** is still clean, run the full suite on the merged result, then squash-merge.
3. On **#10**, merge `main` in (no force-push) and update:
   - PR statuses, including #9's fail-closed fixes.
   - Post-#12 figures: v2 +1.543 (stress +1.463, still fails the 1.5 gate); v3 +1.698, DSR(27) 0.953; EDGAR IC +0.0405, Sharpe -0.019. Check each against the committed CSVs and reports first.
   - The delay finding, and the new next step.

   Then squash-merge.

Stop and report if there is a conflict, a test failure or an unexpected change to a PR head.

## Step 2: First fresh book and Pi review
- Run the snapshot from updated `main` with the real paths. This changes the local rankings and appends to the paper log; back up both first.
- Show you old vs new books, plus the exact files to be added to and removed from the Pi.
- **Copy only after you approve that list.** The Pi currently shows the old book with four ineligible coins.

## Step 3: Build the forward test
Branch `feature/carry-forward-paper-test` from fresh `main`. One Sonnet subagent builds it from this plan (copied to `.claude/plans/carry-forward-paper-test.md`); I review the diff and run the checks.

**`scripts/live_carry_snapshot.py`: make the log trustworthy**
- First write wins. `_upsert_paper_log` currently *replaces* an entry on rerun, which would overwrite the original prices and time. Keep the original and print "already logged".
- Add `prices_at_utc` and unrounded `hl_marks` (mark and `hl_coin`) for every tradable coin. Without them, a position that leaves the book has no exit price, and `k`-prefixed coins can't be mapped back.
- Leave the signal, weights and rule version unchanged. Keep the legacy v1 line byte-identical.

**`scripts/score_paper_log.py` (new, never writes to the log)**
- **Executable P&L (main result):** enter at the logged mark, hold until the next logged book, then rebalance. Subtract hourly Hyperliquid funding for the holding period, and costs at 10 and 19 bp round trip.
- **Model P&L (comparison):** the backtest's close-to-close return for the same books. The difference is the cost of the delay.
- Missed days: the old book is simply held longer, and the gap is reported.
- Exclude v1 entries, unverified books, and books logged more than 48 hours after their close. Flag those logged after 24 hours as late.
- Fail closed on missing marks or missing funding hours. Never count them as zero.
- BTC's weight already includes the hedge, so don't add `btc_hedge_weight` again.
- Print a table and write a gitignored CSV beside the log.

Reuse:
- `fetch_funding_history`, `_post_info`, `_RateLimiter` from `experiments/hyperliquid_carry_v1/fetch_data.py`, plus a new check that every funding hour is present.
- `load_seed_hl_candles` from the snapshot script.
- `COSTS` from `cross_venue_check.py`, and the turnover formula in `long_short_bucket_metrics`.

**`scripts/run_daily_carry.py` (new, the one command)**
- Snapshot → score → Pi sync, stopping at the first failure. It lists missed days, and says so if today's data isn't published yet.
- Sync runs only if `CARRY_SYNC_TARGET` is set in `.env`; you set it after approving step 2. It uses the existing `pi` SSH alias.
- Upload to temporary names, then rename, with rankings last. Remove only stale `*-usd_signals.json` and old `rankings_*.json`; never touch stock files.

**`experiments/hyperliquid_carry_v1/FORWARD_TEST.md` (new, committed before the first scored result)**
- Frozen trial, rules, costs, start date and exclusions.
- 30 books: operations check only (gaps, delay cost, fail-closed events).
- 90 books: compare with the 1-day-late backtest.
- **Stop** if executable drawdown passes -25%, about the worst 1-day-late backtest drawdown at 19 bp.
- **No promotion on Sharpe alone.** At a true Sharpe near 1, a full year gives a t-stat of only about 1.

**`cross_venue_check.py`, its CSV and `REPORT.md`**
- Add the 1- and 2-day delay cases as a reproducible result, and correct the headline claim. Existing rows must not change.

## Verification
- **Tests:** hand-calculated two-book P&L covering long, short, exit, funding sign and costs; missed day; late and v1 exclusions; missing mark or funding hour raises; rerun leaves the log byte-identical; sync never selects stock files.
- **Full suite**, split into parallel parts.
- **Reproduce** the delay table above exactly, and the 12-26 book (14 active, gross 1.4626, hedge -0.0205).
- **End to end on scratch paths:** a real run, a second run the same day, then a scored pair of books. Confirm live file hashes don't change.
- **Sync:** dry run first, then the approved copy; check the Carry Book date on the dashboard.
- Open a PR, run `pr-review-loop`, and **wait for your go to merge**.

## After this
- Start running `python scripts/run_daily_carry.py` each morning after about 7:30 AM Eastern. Until step 3 merges, run the snapshot by itself; those books lack the full price list, so the official test starts with the first book from the new version.
- While evidence builds up, the next research track is EDGAR breadth (`edgar_diff_v2`): it is independent of crypto carry. The 4h/GPU carry work comes later, since it adds more trials on the same history.
- Out of scope: real orders, wallets or keys, holdout unlocks, and scheduled jobs.
