# Hypothesis: `<exp_id>`

- **Status:** Draft / Pre-registered / Testing / Passed / Rejected
- **Owner:** `<name>`
- **Market:** `stocks` | `crypto`
- **Branch:** `exp/<slug>`
- **Locked OOS Holdout Start:** `YYYY-MM-DD` (never touched until final single-shot validation)

## 1. Hypothesis & Economic Mechanism
Who is on the losing/paying side of this signal, and why should it persist net of costs?

## 2. Dataset & Survivorship Check
- Source & exact timestamp alignment (point-in-time, no look-ahead):
- Universe selection rule (must be point-in-time; never today's survivors backwards):
- Heavy cache path (gitignored under `experiments/<exp_id>/artifacts/`):

## 3. Realistic Cost & Impact Assumptions
- Fee (`fee_bps`):
- Spread / slippage (`spread_bps`):
- Impact model (if capacity-sensitive): `src/market_impact.py` (Almgren-Chriss)
- Rebalance cadence & turnover expectations:

## 4. Stage 1 Pass Criteria (Pre-Registered)
- Mean cross-sectional Rank IC > `0.02` (IC-IR > `0.5`)
- Net-of-cost Sharpe > benchmark & > `1.0`
- Multi-trial Deflated Sharpe Ratio (`dsr_multi_trial`) > `0.95`
- Single-shot `--unlock-holdout` confirms sign and order of magnitude

## 5. RL Escalation Gate
Only escalate to downstream RL (`src/trading_env.py` for execution / allocation weighting) **after** Stage 1 passes the untouched holdout vault.
