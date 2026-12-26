# Track A Personal Portfolio Policy Analysis

Data window (spliced US/intl/bonds/muni): through `2026-11-30` (clamped to latest complete CPI month `2026-11-30`).
Tax assumptions: 24% ordinary / 15% long-term federal, 0% state (Florida), 2 bp/side trading cost.
Muni splice check (VTEB/VWITX overlap `2015-08-25..2026-12-24`): monthly corr **0.9870**, ETF CAGR 1.94%, fund CAGR 2.16%, gap 0.214 pts.

## 1. CPI-Adjusted Real Mixes (1992–2026) & 1970s Stagflation Stress

### 1A. Spliced VTI/BND mixes, nominal vs real (monthly closes)

| Mix | Nom CAGR | Real CAGR | Real Vol | Sharpe (nom) | Nom Max DD | Real Max DD | Real Underwater (mo) | Real Worst 12m |
|---|---|---|---|---|---|---|---|---|
| 100/0 | 10.60% | 7.83% | 15.0% | 0.588 | -50.8% | -51.6% | 91 | -43.5% |
| 90/10 | 10.13% | 7.37% | 13.5% | 0.605 | -46.0% | -46.9% | 86 | -39.1% |
| 80/20 | 9.62% | 6.87% | 12.1% | 0.623 | -41.0% | -41.9% | 75 | -34.6% |
| 70/30 | 9.08% | 6.34% | 10.7% | 0.642 | -35.8% | -36.8% | 74 | -30.2% |
| 60/40 | 8.51% | 5.78% | 9.4% | 0.664 | -30.4% | -31.4% | 65 | -25.6% |
| 50/50 | 7.90% | 5.19% | 8.2% | 0.686 | -24.7% | -25.9% | 52 | -22.1% |

### 1B. 1970s stagflation stress (Ken French US market + T-bills proxy)

| Period | Portfolio | Nom CAGR | Inflation | Real CAGR | Nom Max DD | Real Max DD | Real Underwater (mo) |
|---|---|---|---|---|---|---|---|
| 1968-12 to 1982-08 (stagflation) | 100% US stocks | 5.14% | 7.66% | -2.34% | -46.4% | -56.1% | 165 |
| 1968-12 to 1982-08 (stagflation) | 60/40 stocks/T-bills | 6.55% | 7.66% | -1.04% | -24.9% | -36.9% | 116 |
| 1968-12 to 1982-08 (stagflation) | 100% T-bills | 7.51% | 7.66% | -0.14% | 0.0% | -13.5% | 115 |
| 1926-07 to 2026-10 (full French) | 100% US stocks | 10.22% | 3.00% | 7.02% | -83.9% | -79.5% | 186 |
| 1926-07 to 2026-10 (full French) | 60/40 stocks/T-bills | 7.89% | 3.00% | 4.75% | -62.6% | -52.6% | 121 |
| 1926-07 to 2026-10 (full French) | 100% T-bills | 3.19% | 3.00% | 0.19% | 0.0% | -51.7% | 1121 |

## 2. Active Accumulation (DCA + Inflow Rebalancing, $10k start + $1k/mo real)

### 2A. Full spliced period (1992–2026)

| Mix | Mode | Real IRR | TWR Real CAGR | Real Multiple | Acct Real DD | TWR Real DD | Max Drift | Sell Rebals |
|---|---|---|---|---|---|---|---|---|
| 80/20 | inflow_only | 6.77% | 7.24% | 3.94x | -37.1% | -44.9% | 13.5% | 0 |
| 80/20 | inflow_plus_band | 6.72% | 7.24% | 3.89x | -39.0% | -44.9% | 5.0% | 6 |
| 80/20 | annual_december | 6.55% | 6.87% | 3.75x | -38.8% | -41.9% | 9.0% | 34 |
| 70/30 | inflow_only | 6.31% | 6.90% | 3.56x | -31.5% | -41.0% | 15.5% | 0 |
| 70/30 | inflow_plus_band | 6.03% | 6.90% | 3.34x | -33.9% | -41.0% | 5.0% | 8 |
| 70/30 | annual_december | 5.87% | 6.34% | 3.23x | -33.4% | -36.8% | 11.1% | 34 |
| 60/40 | inflow_only | 5.84% | 6.52% | 3.20x | -26.1% | -36.7% | 19.6% | 0 |
| 60/40 | inflow_plus_band | 5.26% | 6.52% | 2.83x | -28.4% | -36.7% | 5.0% | 10 |
| 60/40 | annual_december | 5.17% | 5.78% | 2.77x | -27.9% | -31.4% | 12.1% | 34 |

### 2B. Rolling 10-year and 15-year accumulation windows (`inflow_only`)

| Horizon | Mix | Windows | Med Real IRR | P10 Real IRR | Worst IRR | Worst Mult | Worst Acct DD | Max Drift |
|---|---|---|---|---|---|---|---|---|
| 10y | 80/20 | 296 | 5.87% | 1.96% | -5.81% | 0.74x | -32.8% | 11.3% |
| 10y | 70/30 | 296 | 5.38% | 2.18% | -4.46% | 0.79x | -27.0% | 13.3% |
| 10y | 60/40 | 296 | 4.88% | 2.21% | -3.25% | 0.84x | -21.5% | 13.5% |
| 15y | 80/20 | 236 | 6.35% | 2.32% | -1.07% | 0.92x | -36.4% | 13.1% |
| 15y | 70/30 | 236 | 5.84% | 2.56% | -0.29% | 0.98x | -30.7% | 15.3% |
| 15y | 60/40 | 236 | 5.29% | 2.76% | 0.36% | 1.03x | -25.0% | 15.5% |

## 3. Asset Location & Bond Vehicle Comparison (after dist. + liquidation tax)

Common window: `1992-04-28..2026-11-30`. `After-Tax Equiv CAGR` adjusts Traditional 401k/IRA initial basis by `(1 - 0.24)` so Roth and Traditional are compared on an equal after-tax dollar basis (matches textbook Roth=Trad equivalence when entry and exit tax rates match).

| Stocks | Tax-Adv % | Strategy | Pre-Tax CAGR | After-Tax Equiv | vs Naive (bps/yr) | Dist Tax | Rebal Tax | Final Liq Tax |
|---|---|---|---|---|---|---|---|---|
| 80% | 0% | naive_taxable_bnd | 9.03% | 8.69% | +0.0 | 0.745 | 0.416 | 2.030 |
| 80% | 0% | taxable_muni_vteb | 9.18% | 8.84% | +15.0 | 0.418 | 0.418 | 2.107 |
| 80% | 0% | located_roth_bonds | 9.18% | 8.84% | +15.0 | 0.418 | 0.418 | 2.107 |
| 80% | 0% | located_trad_bonds | 9.18% | 8.84% | +15.0 | 0.418 | 0.418 | 2.107 |
| 80% | 30% | naive_taxable_bnd | 9.03% | 8.69% | +0.0 | 0.745 | 0.416 | 2.030 |
| 80% | 30% | taxable_muni_vteb | 9.18% | 8.84% | +15.0 | 0.418 | 0.418 | 2.107 |
| 80% | 30% | located_roth_bonds | 9.39% | 9.04% | +34.8 | 0.418 | 0.229 | 2.314 |
| 80% | 30% | located_trad_bonds | 9.49% | 9.04% | +34.8 | 0.418 | 0.229 | 3.065 |
| 80% | 50% | naive_taxable_bnd | 9.03% | 8.69% | +0.0 | 0.745 | 0.416 | 2.030 |
| 80% | 50% | taxable_muni_vteb | 9.18% | 8.84% | +15.0 | 0.418 | 0.418 | 2.107 |
| 80% | 50% | located_roth_bonds | 9.50% | 9.23% | +53.0 | 0.312 | 0.000 | 1.920 |
| 80% | 50% | located_trad_bonds | 9.83% | 9.23% | +53.0 | 0.312 | 0.000 | 4.451 |
| 70% | 0% | naive_taxable_bnd | 8.36% | 8.07% | +0.0 | 0.777 | 0.472 | 1.435 |
| 70% | 0% | taxable_muni_vteb | 8.58% | 8.29% | +22.8 | 0.334 | 0.480 | 1.519 |
| 70% | 0% | located_roth_bonds | 8.58% | 8.29% | +22.8 | 0.334 | 0.480 | 1.519 |
| 70% | 0% | located_trad_bonds | 8.58% | 8.29% | +22.8 | 0.334 | 0.480 | 1.519 |
| 70% | 30% | naive_taxable_bnd | 8.36% | 8.07% | +0.0 | 0.777 | 0.472 | 1.435 |
| 70% | 30% | taxable_muni_vteb | 8.58% | 8.29% | +22.8 | 0.334 | 0.480 | 1.519 |
| 70% | 30% | located_roth_bonds | 8.78% | 8.47% | +40.9 | 0.330 | 0.309 | 1.682 |
| 70% | 30% | located_trad_bonds | 8.89% | 8.47% | +40.9 | 0.330 | 0.309 | 2.355 |
| 70% | 50% | naive_taxable_bnd | 8.36% | 8.07% | +0.0 | 0.777 | 0.472 | 1.435 |
| 70% | 50% | taxable_muni_vteb | 8.58% | 8.29% | +22.8 | 0.334 | 0.480 | 1.519 |
| 70% | 50% | located_roth_bonds | 8.92% | 8.62% | +55.1 | 0.309 | 0.131 | 1.760 |
| 70% | 50% | located_trad_bonds | 9.14% | 8.62% | +55.1 | 0.309 | 0.131 | 3.167 |
| 60% | 0% | naive_taxable_bnd | 7.67% | 7.42% | +0.0 | 0.794 | 0.466 | 0.988 |
| 60% | 0% | taxable_muni_vteb | 7.97% | 7.73% | +30.7 | 0.261 | 0.480 | 1.069 |
| 60% | 0% | located_roth_bonds | 7.97% | 7.73% | +30.7 | 0.261 | 0.480 | 1.069 |
| 60% | 0% | located_trad_bonds | 7.97% | 7.73% | +30.7 | 0.261 | 0.480 | 1.069 |
| 60% | 30% | naive_taxable_bnd | 7.67% | 7.42% | +0.0 | 0.794 | 0.466 | 0.988 |
| 60% | 30% | taxable_muni_vteb | 7.97% | 7.73% | +30.7 | 0.261 | 0.480 | 1.069 |
| 60% | 30% | located_roth_bonds | 8.18% | 7.92% | +49.5 | 0.254 | 0.321 | 1.201 |
| 60% | 30% | located_trad_bonds | 8.31% | 7.92% | +49.5 | 0.254 | 0.321 | 1.870 |
| 60% | 50% | naive_taxable_bnd | 7.67% | 7.42% | +0.0 | 0.794 | 0.466 | 0.988 |
| 60% | 50% | taxable_muni_vteb | 7.97% | 7.73% | +30.7 | 0.261 | 0.480 | 1.069 |
| 60% | 50% | located_roth_bonds | 8.27% | 8.01% | +58.5 | 0.258 | 0.309 | 1.237 |
| 60% | 50% | located_trad_bonds | 8.47% | 8.01% | +58.5 | 0.258 | 0.309 | 2.270 |

## 4. Structural International Tail-Risk Stress Test

### 4A. 1996–2026 spliced VTI/VXUS inside 70/30 and 60/40 (real terms)

| Mix | Intl % of Stocks | Nom CAGR | Real CAGR | vs 0% Intl (bps/yr) | Real Max DD | Worst 10y Real |
|---|---|---|---|---|---|---|
| 70/30 | 0% | 8.62% | 5.94% | +0.0 | -36.8% | -2.05% |
| 70/30 | 20% | 8.08% | 5.40% | -53.1 | -38.1% | -1.62% |
| 70/30 | 30% | 7.80% | 5.13% | -80.3 | -38.7% | -1.41% |
| 70/30 | 40% | 7.51% | 4.85% | -108.1 | -39.3% | -1.20% |
| 60/40 | 0% | 8.07% | 5.40% | +0.0 | -31.4% | -1.21% |
| 60/40 | 20% | 7.60% | 4.94% | -45.4 | -32.6% | -0.82% |
| 60/40 | 30% | 7.36% | 4.71% | -68.7 | -33.1% | -0.62% |
| 60/40 | 40% | 7.12% | 4.47% | -92.4 | -33.7% | -0.43% |

### 4B. Single-country 10y & 20y rolling CAGR tail risk (nominal; US & Germany total-return, others price-only)

| Market | Type | Start | Full CAGR | Max DD (mo) | 10y Min | 10y P10 | 10y Med | 10y % Neg | 20y Min |
|---|---|---|---|---|---|---|---|---|---|
| US | total | 1926-07-31 | 10.22% | -83.9% | -5.63% | 3.51% | 11.15% | 4.8% | 1.53% |
| Japan | price_only | 1978-01-31 | 5.30% | -80.6% | -9.36% | -6.22% | 2.91% | 40.8% | -6.95% |
| Canada | price_only | 1979-06-30 | 6.75% | -45.1% | 0.58% | 2.47% | 5.62% | 0.0% | 1.75% |
| UK | price_only | 1984-01-31 | 5.56% | -48.5% | -4.66% | 0.31% | 3.66% | 8.6% | -0.72% |
| Australia | price_only | 1985-01-31 | 6.06% | -51.4% | -1.35% | 1.83% | 5.05% | 3.1% | 2.48% |
| Hong Kong | price_only | 1986-12-31 | 5.69% | -59.1% | -3.80% | 0.04% | 3.97% | 10.0% | 0.77% |
| Germany | total | 1987-12-31 | 8.72% | -68.3% | -3.07% | 1.88% | 7.62% | 6.1% | 1.35% |
| France | price_only | 1990-03-31 | 3.89% | -60.5% | -6.21% | -2.89% | 4.47% | 22.5% | -1.77% |
| EqualWeight_Basket | mixed (2 total, 6 price) | 1990-03-31 | 6.33% | -51.0% | -1.21% | 2.13% | 5.79% | 4.1% | 1.56% |

## Limits

- Monthly closes slightly understate intra-month peak-to-trough drawdowns compared with daily closes.
- Pre-1986 stagflation stress uses T-bills instead of aggregate bonds (conservative: long bonds suffered heavier real losses as yields rose).
- Asset location compares a single lump-sum starting cohort; ongoing contributions reduce taxable rebalancing sells further (see Section 2).
- Six of seven foreign indexes exclude dividends (~2–4%/yr), which lowers their raw nominal CAGRs vs US and Germany.
