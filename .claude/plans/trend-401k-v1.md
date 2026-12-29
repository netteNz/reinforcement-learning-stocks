# `trend_401k_v1`: paired sell and buy rules in a 401(k)

Approved in chat 2026-12-29. Rules, data and pass limits: `experiments/trend_401k_v1/HYPOTHESIS.md`.

- The user chose to reopen the parked 60/40-with-trend idea as an experiment, for a 401(k) starting January 2027.
- Account: tax-free, monthly contributions from $0. 70/30 decides, 80/20 is reported. No taxable version.
- Sell and buy are scored as one trade. The win counter is reported with win and loss sizes, never maximised.
- The learner maximises Sharpe over T-bills. The user agreed to this goal and to the eight signals before any result.
- Out of scope: real money, changes to `docs/INVESTMENT_POLICY.md`, new signals or goals after seeing results.
