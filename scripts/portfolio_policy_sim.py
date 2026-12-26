#!/usr/bin/env python3
"""Track A personal portfolio policy simulation runner.

Reads git-ignored data/funds/ (VTI, VTSMX, VXUS, VGTSX, BND, VBMFX, VTEB, VWITX, _IRX,
cpi_monthly.parquet, french_daily.parquet, foreign/*.parquet) and writes:
  data/audit/portfolio_policy/
    - stagflation_1970s.csv
    - real_mixes_1992_2026.csv
    - accumulation_full.csv
    - accumulation_rolling.csv
    - asset_location.csv
    - intl_mixes_real.csv
    - intl_markets_tail.csv
    - summary.md

Usage:
    .venv/Scripts/python scripts/portfolio_policy_sim.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fund_backtest import (  # noqa: E402
    FUNDS_DIR,
    cash_returns,
    last_complete_month_end,
    load_fund,
    overlap_stats,
    simulate_mix,
    splice,
    to_monthly,
)
from src.portfolio_policy import (  # noqa: E402
    compare_asset_location,
    international_tail_analysis,
    load_cpi,
    real_metrics,
    rolling_accumulation_windows,
    simulate_accumulation,
    stagflation_1970s_stress,
)

OUT = ROOT / "data" / "audit" / "portfolio_policy"

MIXES = ((1.0, 0.0), (0.9, 0.1), (0.8, 0.2), (0.7, 0.3), (0.6, 0.4), (0.5, 0.5))
FOREIGN_MAP = {
    "Japan": ("_N225.parquet", "1978-01-04"),
    "Canada": ("_GSPTSE.parquet", "1979-06-29"),
    "UK": ("_FTSE.parquet", "1984-01-03"),
    "Australia": ("_AORD.parquet", "1985-01-02"),
    "Hong Kong": ("_HSI.parquet", "1986-12-31"),
    "Germany": ("_GDAXI.parquet", "1987-12-30"),
    "France": ("_FCHI.parquet", "1990-03-01"),
}
ORD_RATE = 0.24
LT_RATE = 0.15
COST_BPS = 2.0


def _pct(x: float, d: int = 2) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x * 100:.{d}f}%"


def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def _load_foreign_closes(end_date: str) -> Dict[str, pd.Series]:
    foreign_dir = FUNDS_DIR / "foreign"
    out: Dict[str, pd.Series] = {}
    for name, (fname, start_s) in FOREIGN_MAP.items():
        df = pd.read_parquet(foreign_dir / fname)
        if "Date" not in df.columns and df.index.name == "Date":
            df = df.reset_index()
        df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()
        s = df.sort_values("Date").drop_duplicates("Date").set_index("Date")["Close"].astype(float)
        out[name] = s.loc[pd.Timestamp(start_s):pd.Timestamp(end_date)]
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    # Load raw funds & CPI
    vti = load_fund("VTI", FUNDS_DIR)
    vtsmx = load_fund("VTSMX", FUNDS_DIR)
    vxus = load_fund("VXUS", FUNDS_DIR)
    vgtsx = load_fund("VGTSX", FUNDS_DIR)
    bnd = load_fund("BND", FUNDS_DIR)
    vbmfx = load_fund("VBMFX", FUNDS_DIR)
    vteb = load_fund("VTEB", FUNDS_DIR)
    vwitx = load_fund("VWITX", FUNDS_DIR)
    irx = load_fund("^IRX", FUNDS_DIR)["Close"]
    cpi = load_cpi(FUNDS_DIR)
    french = pd.read_parquet(FUNDS_DIR / "french_daily.parquet")
    french["Date"] = pd.to_datetime(french["Date"]).dt.normalize()

    us_sp = splice(vti, vtsmx)
    intl_sp = splice(vxus, vgtsx)
    bond_sp = splice(bnd, vbmfx)
    muni_sp = splice(vteb, vwitx)
    muni_ov = overlap_stats(vteb, vwitx)

    common_last = min(vti.index[-1], vxus.index[-1], bnd.index[-1], vteb.index[-1], vtsmx.index[-1], vgtsx.index[-1], vbmfx.index[-1], vwitx.index[-1])
    end_daily = last_complete_month_end(vti.index[vti.index <= common_last])
    # Clamp to last CPI month end so real returns never forward-fill
    end_daily = min(end_daily, cpi.index[-1])
    # Snap end_daily to last trading day <= end_daily
    end_daily = vti.index[vti.index <= end_daily][-1]

    us_ret = us_sp.loc[:end_daily]
    intl_ret = intl_sp.loc[:end_daily]
    bond_ret = bond_sp.loc[:end_daily]
    muni_ret = muni_sp.loc[:end_daily]

    # 1. 1970s stagflation stress + 1992-2026 CPI-adjusted mixes
    stag_df = stagflation_1970s_stress(french, cpi)
    stag_df.to_csv(OUT / "stagflation_1970s.csv", index=False)

    start_mix = max(us_sp.attrs["first_date"], bond_sp.attrs["first_date"])
    aligned_mix = pd.DataFrame({
        "us": us_ret["total"],
        "bonds": bond_ret["total"],
    }).loc[lambda d: (d.index > start_mix) & (d.index <= end_daily)].fillna(0.0)
    cal_mix = pd.DatetimeIndex([start_mix]).append(aligned_mix.index)
    cash_mix = cash_returns(irx, cal_mix)

    real_mix_rows = []
    for sw, bw in MIXES:
        eq = simulate_mix(aligned_mix, {"us": sw, "bonds": bw}, cost_bps=COST_BPS, start=start_mix)
        rm = real_metrics(eq, cash_mix, cpi)
        real_mix_rows.append({"mix": f"{int(sw*100)}/{int(bw*100)}", "stocks": sw, "bonds": bw, **rm})
    real_mix_df = pd.DataFrame(real_mix_rows)
    real_mix_df.to_csv(OUT / "real_mixes_1992_2026.csv", index=False)

    # 2. Active accumulation (DCA + inflow rebalancing)
    m_ret_us_bond = pd.DataFrame({
        "us": to_monthly((1.0 + aligned_mix["us"]).cumprod()),
        "bonds": to_monthly((1.0 + aligned_mix["bonds"]).cumprod()),
    }).dropna()
    # Keep only months present in CPI and with prior month-end in CPI
    valid_m = [dt for dt in m_ret_us_bond.index if dt in cpi.index and (dt - pd.DateOffset(months=1)).to_period("M").to_timestamp(how="end").normalize() in cpi.index]
    m_ret_us_bond = m_ret_us_bond.loc[valid_m]

    acc_rows = []
    for sw, bw in ((0.8, 0.2), (0.7, 0.3), (0.6, 0.4)):
        for mode in ("inflow_only", "inflow_plus_band", "annual_december"):
            res = simulate_accumulation(
                m_ret_us_bond, {"us": sw, "bonds": bw},
                initial=10_000.0, monthly_contrib=1_000.0, cpi_monthly=cpi,
                mode=mode, band=0.05, cost_bps=COST_BPS, cap_gains_tax=LT_RATE,
            )
            acc_rows.append({
                "mix": f"{int(sw*100)}/{int(bw*100)}",
                "mode": mode,
                "start": str(m_ret_us_bond.index[0].date()),
                "end": str(m_ret_us_bond.index[-1].date()),
                "real_irr": res["real_irr"],
                "twr_real_cagr": res["twr_real_cagr"],
                "real_multiple": res["real_multiple"],
                "max_drawdown_real": res["max_drawdown_real"],
                "twr_max_drawdown_real": res["twr_max_drawdown_real"],
                "max_abs_drift": res["max_abs_drift"],
                "sell_rebalances": res["sell_rebalances"],
                "tax_paid_real": res["tax_paid_real"],
            })
    acc_df = pd.DataFrame(acc_rows)
    acc_df.to_csv(OUT / "accumulation_full.csv", index=False)

    # Rolling 10y and 15y accumulation windows (inflow_only, $10k start + $1k/mo real)
    roll_rows = []
    for horizon in (10, 15):
        for sw, bw in ((0.8, 0.2), (0.7, 0.3), (0.6, 0.4)):
            wdf = rolling_accumulation_windows(
                m_ret_us_bond, {"us": sw, "bonds": bw}, cpi,
                horizon_years=horizon, initial=10_000.0, monthly_contrib=1_000.0,
                mode="inflow_only", cost_bps=COST_BPS,
            )
            roll_rows.append({
                "horizon_years": horizon,
                "mix": f"{int(sw*100)}/{int(bw*100)}",
                "windows": int(len(wdf)),
                "median_real_irr": float(wdf["real_irr"].median()),
                "p10_real_irr": float(wdf["real_irr"].quantile(0.10)),
                "worst_real_irr": float(wdf["real_irr"].min()),
                "worst_real_multiple": float(wdf["real_multiple"].min()),
                "worst_acct_dd_real": float(wdf["max_drawdown_real"].min()),
                "worst_twr_dd_real": float(wdf["twr_max_drawdown_real"].min()),
                "max_drift_seen": float(wdf["max_abs_drift"].max()),
            })
    roll_df = pd.DataFrame(roll_rows)
    roll_df.to_csv(OUT / "accumulation_rolling.csv", index=False)

    # 3. Asset location & muni matrix
    loc_frames = []
    for sw in (0.80, 0.70, 0.60):
        for adv in (0.0, 0.30, 0.50):
            loc_frames.append(compare_asset_location(
                us_ret[["price", "div_yield"]],
                bond_ret[["price", "div_yield"]],
                muni_ret[["price", "div_yield"]],
                stock_weight=sw, tax_adv_share=adv,
                ord_rate=ORD_RATE, lt_rate=LT_RATE, cost_bps=COST_BPS,
            ))
    loc_df = pd.concat(loc_frames, ignore_index=True)
    loc_df.to_csv(OUT / "asset_location.csv", index=False)

    # 4. Structural international tail-risk stress test
    foreign_end = "2026-10-30"
    foreign_closes = _load_foreign_closes(foreign_end)
    fr_idx = french.sort_values("Date").set_index("Date")
    french_us_index = (1.0 + fr_idx["mkt"].astype(float)).cumprod().loc[:pd.Timestamp(foreign_end)]
    intl_out = international_tail_analysis(
        us_ret, intl_ret, bond_ret, cpi,
        foreign_closes=foreign_closes,
        french_us_index=french_us_index,
        stock_weights=(0.70, 0.60),
        intl_shares=(0.0, 0.20, 0.30, 0.40),
        cost_bps=COST_BPS,
    )
    intl_mix_df = intl_out["part_a_mixes"]
    intl_mkt_df = intl_out["part_b_markets"]
    intl_mix_df.to_csv(OUT / "intl_mixes_real.csv", index=False)
    intl_mkt_df.to_csv(OUT / "intl_markets_tail.csv", index=False)

    # Build summary.md
    lines = [
        "# Track A Personal Portfolio Policy Analysis",
        "",
        f"Data window (spliced US/intl/bonds/muni): through `{end_daily.date()}` (clamped to latest complete CPI month `{cpi.index[-1].date()}`).",
        f"Tax assumptions: {ORD_RATE*100:.0f}% ordinary / {LT_RATE*100:.0f}% long-term federal, 0% state (Florida), {COST_BPS:.0f} bp/side trading cost.",
        f"Muni splice check (VTEB/VWITX overlap `{muni_ov['start'].date()}..{muni_ov['end'].date()}`): monthly corr **{muni_ov['monthly_corr']:.4f}**, ETF CAGR {_pct(muni_ov['cagr_etf'])}, fund CAGR {_pct(muni_ov['cagr_fund'])}, gap {muni_ov['gap_points']:.3f} pts.",
        "",
        "## 1. CPI-Adjusted Real Mixes (1992–2026) & 1970s Stagflation Stress",
        "",
        "### 1A. Spliced VTI/BND mixes, nominal vs real (monthly closes)",
        "",
        _md(pd.DataFrame({
            "Mix": real_mix_df["mix"],
            "Nom CAGR": real_mix_df["nominal_cagr"].map(lambda x: _pct(x)),
            "Real CAGR": real_mix_df["real_cagr"].map(lambda x: _pct(x)),
            "Real Vol": real_mix_df["real_vol"].map(lambda x: _pct(x, 1)),
            "Sharpe (nom)": real_mix_df["sharpe_vs_tbills"].map(lambda x: f"{x:.3f}"),
            "Nom Max DD": real_mix_df["nominal_max_dd_monthly"].map(lambda x: _pct(x, 1)),
            "Real Max DD": real_mix_df["real_max_dd_monthly"].map(lambda x: _pct(x, 1)),
            "Real Underwater (mo)": real_mix_df["real_underwater_months"],
            "Real Worst 12m": real_mix_df["real_worst_12m"].map(lambda x: _pct(x, 1)),
        })),
        "",
        "### 1B. 1970s stagflation stress (Ken French US market + T-bills proxy)",
        "",
        _md(pd.DataFrame({
            "Period": stag_df["period"],
            "Portfolio": stag_df["portfolio"],
            "Nom CAGR": stag_df["nominal_cagr"].map(lambda x: _pct(x)),
            "Inflation": stag_df["inflation_cagr"].map(lambda x: _pct(x)),
            "Real CAGR": stag_df["real_cagr"].map(lambda x: _pct(x)),
            "Nom Max DD": stag_df["nominal_max_dd"].map(lambda x: _pct(x, 1)),
            "Real Max DD": stag_df["real_max_dd"].map(lambda x: _pct(x, 1)),
            "Real Underwater (mo)": stag_df["real_underwater_months"],
        })),
        "",
        "## 2. Active Accumulation (DCA + Inflow Rebalancing, $10k start + $1k/mo real)",
        "",
        "### 2A. Full spliced period (1992–2026)",
        "",
        _md(pd.DataFrame({
            "Mix": acc_df["mix"],
            "Mode": acc_df["mode"],
            "Real IRR": acc_df["real_irr"].map(lambda x: _pct(x)),
            "TWR Real CAGR": acc_df["twr_real_cagr"].map(lambda x: _pct(x)),
            "Real Multiple": acc_df["real_multiple"].map(lambda x: f"{x:.2f}x"),
            "Acct Real DD": acc_df["max_drawdown_real"].map(lambda x: _pct(x, 1)),
            "TWR Real DD": acc_df["twr_max_drawdown_real"].map(lambda x: _pct(x, 1)),
            "Max Drift": acc_df["max_abs_drift"].map(lambda x: _pct(x, 1)),
            "Sell Rebals": acc_df["sell_rebalances"],
        })),
        "",
        "### 2B. Rolling 10-year and 15-year accumulation windows (`inflow_only`)",
        "",
        _md(pd.DataFrame({
            "Horizon": roll_df["horizon_years"].map(lambda y: f"{y}y"),
            "Mix": roll_df["mix"],
            "Windows": roll_df["windows"],
            "Med Real IRR": roll_df["median_real_irr"].map(lambda x: _pct(x)),
            "P10 Real IRR": roll_df["p10_real_irr"].map(lambda x: _pct(x)),
            "Worst IRR": roll_df["worst_real_irr"].map(lambda x: _pct(x)),
            "Worst Mult": roll_df["worst_real_multiple"].map(lambda x: f"{x:.2f}x"),
            "Worst Acct DD": roll_df["worst_acct_dd_real"].map(lambda x: _pct(x, 1)),
            "Max Drift": roll_df["max_drift_seen"].map(lambda x: _pct(x, 1)),
        })),
        "",
        "## 3. Asset Location & Bond Vehicle Comparison (after dist. + liquidation tax)",
        "",
        f"Common window: `{loc_df['start'].iloc[0]}..{loc_df['end'].iloc[0]}`. `After-Tax Equiv CAGR` adjusts Traditional 401k/IRA initial basis by `(1 - {ORD_RATE:.2f})` so Roth and Traditional are compared on an equal after-tax dollar basis (matches textbook Roth=Trad equivalence when entry and exit tax rates match).",
        "",
        _md(pd.DataFrame({
            "Stocks": loc_df["stock_weight"].map(lambda x: f"{int(round(x*100))}%"),
            "Tax-Adv %": loc_df["tax_adv_share"].map(lambda x: f"{int(round(x*100))}%"),
            "Strategy": loc_df["strategy"],
            "Pre-Tax CAGR": loc_df["cagr_pretax"].map(lambda x: _pct(x)),
            "After-Tax Equiv": loc_df["cagr_after_tax_equiv"].map(lambda x: _pct(x)),
            "vs Naive (bps/yr)": loc_df["bps_vs_naive"].map(lambda x: f"{x:+.1f}"),
            "Dist Tax": loc_df["dist_tax_paid"].map(lambda x: f"{x:.3f}"),
            "Rebal Tax": loc_df["rebal_tax_paid"].map(lambda x: f"{x:.3f}"),
            "Final Liq Tax": loc_df["final_liq_tax"].map(lambda x: f"{x:.3f}"),
        })),
        "",
        "## 4. Structural International Tail-Risk Stress Test",
        "",
        "### 4A. 1996–2026 spliced VTI/VXUS inside 70/30 and 60/40 (real terms)",
        "",
        _md(pd.DataFrame({
            "Mix": intl_mix_df["mix"],
            "Intl % of Stocks": intl_mix_df["intl_share_of_stocks"].map(lambda x: f"{int(round(x*100))}%"),
            "Nom CAGR": intl_mix_df["nominal_cagr"].map(lambda x: _pct(x)),
            "Real CAGR": intl_mix_df["real_cagr"].map(lambda x: _pct(x)),
            "vs 0% Intl (bps/yr)": intl_mix_df["bps_vs_0pct_intl"].map(lambda x: f"{x:+.1f}"),
            "Real Max DD": intl_mix_df["real_max_dd"].map(lambda x: _pct(x, 1)),
            "Worst 10y Real": intl_mix_df["worst_10y_real_cagr"].map(lambda x: _pct(x)),
        })),
        "",
        "### 4B. Single-country 10y & 20y rolling CAGR tail risk (nominal; US & Germany total-return, others price-only)",
        "",
        _md(pd.DataFrame({
            "Market": intl_mkt_df["market"],
            "Type": intl_mkt_df["return_type"],
            "Start": intl_mkt_df["start"],
            "Full CAGR": intl_mkt_df["full_cagr"].map(lambda x: _pct(x)),
            "Max DD (mo)": intl_mkt_df["max_dd_monthly"].map(lambda x: _pct(x, 1)),
            "10y Min": intl_mkt_df["r10_min"].map(lambda x: _pct(x)),
            "10y P10": intl_mkt_df["r10_p10"].map(lambda x: _pct(x)),
            "10y Med": intl_mkt_df["r10_median"].map(lambda x: _pct(x)),
            "10y % Neg": intl_mkt_df["r10_pct_neg"].map(lambda x: _pct(x, 1)),
            "20y Min": intl_mkt_df["r20_min"].map(lambda x: _pct(x)),
        })),
        "",
        "## Limits",
        "",
        "- Monthly closes slightly understate intra-month peak-to-trough drawdowns compared with daily closes.",
        "- Pre-1986 stagflation stress uses T-bills instead of aggregate bonds (conservative: long bonds suffered heavier real losses as yields rose).",
        "- Asset location compares a single lump-sum starting cohort; ongoing contributions reduce taxable rebalancing sells further (see Section 2).",
        "- Six of seven foreign indexes exclude dividends (~2–4%/yr), which lowers their raw nominal CAGRs vs US and Germany.",
        "",
    ]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote Track A outputs and summary to {OUT / 'summary.md'}")


if __name__ == "__main__":
    main()
