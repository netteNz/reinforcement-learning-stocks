# Investment Policy Statement (Personal Portfolio)

**Effective:** 2026-12-26  
**Profile:** Active accumulation (regular monthly contributions, 10+ year horizon), mix of taxable (Florida: 0% state, 24% ordinary / 15% LT federal assumed) and tax-advantaged (401(k)/IRA/Roth) accounts, ~35% drawdown tolerance.  
**Evidence base:** [`data/audit/portfolio_policy/summary.md`](../data/audit/portfolio_policy/summary.md), [`data/audit/fund_backtests/summary.md`](../data/audit/fund_backtests/summary.md), [`sessions/session-2026-12-10-s1-s3-conclusions.md`](../sessions/session-2026-12-10-s1-s3-conclusions.md), [`sessions/session-2026-12-11-fund-backtests-and-buyback-rule.md`](../sessions/session-2026-12-11-fund-backtests-and-buyback-rule.md).

---

## 1. Target Allocation

**Core target: `70/30` (70% global equities / 30% bonds) while actively contributing; step down to `60/40` once annual contributions are small relative to portfolio size (or within ~10 years of withdrawals).**

| Sleeve | Weight inside 70/30 | Weight inside 60/40 | Vehicle |
|---|---:|---:|---|
| US Total Stock Market | 52.5% (75% of stocks) | 45.0% (75% of stocks) | `VTI` (0.03%) |
| Total International Stock | 17.5% (25% of stocks) | 15.0% (25% of stocks) | `VXUS` (0.05%) |
| Total Bond / Tax-Exempt Muni | 30.0% | 40.0% | `BND` (0.03%) in tax-advantaged; `VTEB` in taxable |

*Alternative one-fund equity sleeve: `VT` (~62% US / ~38% intl) is acceptable if simplicity outweighs fine-tuning the international share.*

### Why this mix (1992–2026 data through 2026-11-30)
- **Drawdown math (monthly closes, CPI-adjusted):**
  - Lump sum: `60/40` `-31.4%` real (`-34.0%` daily nominal); `70/30` `-36.8%` real (`-39.8%` daily nominal); `80/20` `-41.9%` real.
  - Active accumulation (`$10k` start + `$1k/mo` real, `inflow_only`): **`70/30` `-31.5%` real account DD** (`6.31%` real IRR, worst 15y window `-30.7%`); **`60/40` `-26.1%` real account DD** (`5.84%` real IRR, worst 15y window `+0.36%/yr` real, `1.03x`).
- **Stagflation caveat (1968-12 to 1982-08, 7.66% inflation):** Neither stocks (`-2.34%/yr` real, `-56.1%` DD) nor 60/40 stocks/T-bills (`-1.04%/yr` real, `-36.9%` DD) protect against sustained inflation shocks in real terms. Staying invested and maintaining real savings rate is the primary defense.
- **Why 25% international (20–30% band) despite 1996–2026 drag:**
  - The Dec 11 test (`FAIL`, 31.9% rolling 10y Sharpe win rate) tested whether `VXUS` *outperformed* the US during the strongest 30-year US streak in modern history.
  - Framed as **tail-risk insurance**, even during 1996–2026, adding 20–30% `VXUS` **improved the worst 10-year real CAGR**: inside `70/30`, from `-2.05%/yr` (0% intl) to **`-1.62%/yr`** (20%) and **`-1.41%/yr`** (30%); inside `60/40`, from `-1.21%` to **`-0.82%`** / **`-0.62%`**. Drag was `-45` to `-80 bps/yr` over that US-dominated window.
  - Across 8 single-country histories (US & Germany total-return; 6 price-only), an equal-weighted basket held its worst 10y window to **`-1.21%/yr`** (`4.1%` negative windows), vs Japan (`-9.36%`, `40.8%` negative), France (`-6.21%`), US (`-5.63%`), and UK (`-4.66%`).

---

## 2. Asset Location Priority (Free After-Tax Return)

Tax-aware placement is worth **+35 to +59 bps/yr after tax** (1992–2026, 24% ord / 15% LT, including final liquidation tax) with **zero market-timing risk**:

1. **Tax-advantaged accounts (401(k)/IRA/Roth) first → Bonds (`BND`).** Avoids the 24% ordinary tax drag on bond distributions and enables tax-free rebalancing.
2. **Taxable brokerage → Equities (`VTI`, `VXUS`).** Low turnover, qualified dividends taxed at 15%, long-term gains deferred, and foreign tax credit on `VXUS`.
3. **Overflow bonds (when bonds > tax-advantaged space) → Tax-exempt munis (`VTEB`).** Even with 0% tax-advantaged space, replacing taxable `BND` with `VTEB`/`VWITX` saved **+15.0 bps/yr** (80/20), **+22.8 bps/yr** (70/30), and **+30.7 bps/yr** (60/40) after tax.

*Note on Traditional vs Roth: when entry and exit marginal tax rates match, after-tax growth is mathematically identical (`located_roth_bonds == located_trad_bonds` at +40.9 bps/yr for 70/30 with 30% tax-advantaged space, +55.1 bps/yr with 50%). Choose Traditional vs Roth based on current vs expected retirement marginal tax bracket.*

---

## 3. Contributions & Rebalancing Protocol

- **Monthly cadence (`inflow_only` first):** Direct 100% of each new monthly contribution to whichever sleeve is most underweight relative to target (water-filling shortfall). Do not sell to rebalance under normal drift.
  - Backtest evidence (1992–2026): `inflow_only` outperformed `annual_december` by **+22 to +67 bps/yr real IRR** across `80/20`, `70/30`, and `60/40`, with **0 sell rebalances** (vs 34).
- **Hard drift guardrail (`±5%` inside tax-advantaged):** If a sleeve drifts more than `5` percentage points from target *after* new inflows, rebalance **inside tax-advantaged accounts first** (zero tax). Sell inside taxable accounts only if tax-advantaged swaps cannot restore the band and the tax cost is justified (prefer specific-ID high-basis lots or tax-loss harvesting during drawdowns).
- **Annual review (once per year):** Confirm savings rate, asset location as account balances grow, and glide-path shift (`70/30` → `60/40`) as portfolio-to-contribution ratio rises.

---

## 4. Closed / Do Not Revisit

The following tracks were tested with pre-registered gates and are **permanently closed** — do not re-open them on already-seen data:

- **Single-stock Binary PPO / RL timing & exit rules:** NVDA `NOT VALIDATED` (blocked legacy orders), AMD collapsed, MU `DEMOTE` (99% long), AMZN/GOOGL orphaned. All set `production_ready: false` in `staging/models/ensemble_config.json`; `EnsembleAgent` enforces this gate.
- **Daily US equity price/TA signal search & volatility sizing:** Stage 2 vol sizing `DROP`; Stage 3 wide feature test `INCONCLUSIVE` (0/18 cells passed, 1d/5d dead on cost).
- **Equity market-timing rules:** Plain 200-day SMA trend rule passed its US test by only `3 bps` (`8.85%` a year vs a pass line of `8.82%`, which is holding's `9.82%` minus 1 point), fails at ≥32% tax, lost 2010–2026 by `4.16%/yr`, and returned less than buy-and-hold after tax in 6 of 7 foreign markets (Canada by just 0.2 points a year). The `halfway` buy-back rule failed foreign validation (1/7 markets). No clean unseen equity history remains; recovery-buying rules and 60/40-with-trend are parked.
