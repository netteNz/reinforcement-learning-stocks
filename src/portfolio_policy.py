"""Track A personal portfolio policy analysis:
  1. CPI-U deflation and real-return metrics (including 1970s stagflation stress).
  2. Active accumulation (DCA) with inflow-only, inflow+band, and annual-December rebalancing,
     plus exact money-weighted real IRR (pure-numpy bisection; no extra dependencies).
  3. Asset location & bond vehicle comparison (taxable BND vs taxable muni VTEB/VWITX vs
     bonds-first in Roth vs Traditional 401k/IRA, with liquidation tax and Trad-equivalence).
  4. Structural international tail-risk stress test across 8 equity markets.

Pure pandas/numpy; no network. Reuses helpers from src/fund_backtest.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from src.fund_backtest import (
    DAYS_PER_YEAR,
    FUNDS_DIR,
    MONTHS_PER_YEAR,
    _month_end_levels,
    cagr,
    max_drawdown,
    monthly_cash,
    to_monthly,
)

CPI_FILE = "cpi_monthly.parquet"
STAGFLATION_SPAN = ("1968-12-31", "1982-08-31")
TOTAL_RETURN_MARKETS = frozenset({"US", "Germany"})


# ---------------------------------------------------------------------------
# 1. CPI and real returns
# ---------------------------------------------------------------------------

def load_cpi(funds_dir: Path = FUNDS_DIR) -> pd.Series:
    """Monthly CPI-U index indexed by calendar month-end (matching _month_end_levels)."""
    path = Path(funds_dir) / CPI_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run scripts/fetch_portfolio_data.py first")
    df = pd.read_parquet(path)
    if "Date" not in df.columns or "cpi" not in df.columns:
        raise ValueError(f"{path.name}: expected columns ['Date', 'cpi']")
    dates = pd.to_datetime(df["Date"]).dt.to_period("M").dt.to_timestamp(how="end").dt.normalize()
    s = pd.Series(df["cpi"].astype(float).to_numpy(), index=dates, name="cpi")
    return s.sort_index()[~s.index.duplicated(keep="last")]


def to_real_monthly(nominal_equity: pd.Series, cpi_monthly: pd.Series) -> pd.Series:
    """Convert nominal equity curve to month-end real equity over overlapping months.

    No forward-filling beyond the last available CPI month. Output starts at 1.0 (or
    nominal_equity's first overlapping level, normalized by CPI_0).
    """
    eq_m = _month_end_levels(nominal_equity.astype(float))
    common = eq_m.index.intersection(cpi_monthly.index).sort_values()
    if len(common) < 2:
        raise ValueError("need at least 2 overlapping months between equity and CPI")
    cpi = cpi_monthly.loc[common].astype(float)
    real = eq_m.loc[common] / (cpi / float(cpi.iloc[0]))
    real = real / float(real.iloc[0])
    real.name = "real_equity"
    return real


def _longest_underwater_months(equity_m: pd.Series) -> int:
    v = equity_m.to_numpy(dtype=np.float64)
    peak, peak_i, under, longest = v[0], 0, False, 0
    for i in range(1, len(v)):
        if v[i] >= peak * (1.0 - 1e-12):
            if under:
                longest = max(longest, i - peak_i)
                under = False
            peak, peak_i = max(peak, v[i]), i
        else:
            under = True
    if under:
        longest = max(longest, len(v) - 1 - peak_i)
    return int(longest)


def _cagr_from_months(eq_m: pd.Series) -> float:
    n_months = len(eq_m) - 1
    if n_months <= 0:
        return float("nan")
    return float((float(eq_m.iloc[-1]) / float(eq_m.iloc[0])) ** (MONTHS_PER_YEAR / n_months) - 1.0)


def real_metrics(
    nominal_equity: pd.Series,
    cash_daily: pd.Series,
    cpi_monthly: pd.Series,
) -> Dict[str, object]:
    """Summary of nominal and CPI-adjusted real metrics over overlapping complete months."""
    eq_m = _month_end_levels(nominal_equity.astype(float))
    common = eq_m.index.intersection(cpi_monthly.index).sort_values()
    if len(common) < 2:
        raise ValueError("need at least 2 overlapping months between equity and CPI")
    eq_m = eq_m.loc[common] / float(eq_m.loc[common[0]])
    cpi = cpi_monthly.loc[common].astype(float)
    cpi_rel = cpi / float(cpi.iloc[0])
    real_eq = eq_m / cpi_rel

    nom_r = (eq_m / eq_m.shift(1) - 1.0).iloc[1:]
    real_r = (real_eq / real_eq.shift(1) - 1.0).iloc[1:]
    infl_r = (cpi_rel / cpi_rel.shift(1) - 1.0).iloc[1:]

    cash_m = monthly_cash(cash_daily, nominal_equity.index).reindex(nom_r.index)
    if cash_m.isna().any():
        # Fallback if equity starts mid-month and cash_m aligns from second month
        common_r = nom_r.index.intersection(cash_m.dropna().index)
        ex_nom = (nom_r.loc[common_r] - cash_m.loc[common_r]).to_numpy(dtype=np.float64)
        real_cash = (1.0 + cash_m.loc[common_r]) / (1.0 + infl_r.loc[common_r]) - 1.0
        ex_real = (real_r.loc[common_r] - real_cash).to_numpy(dtype=np.float64)
    else:
        ex_nom = (nom_r - cash_m).to_numpy(dtype=np.float64)
        real_cash = (1.0 + cash_m) / (1.0 + infl_r) - 1.0
        ex_real = (real_r - real_cash).to_numpy(dtype=np.float64)

    sd_nom = float(ex_nom.std())
    sd_real = float(ex_real.std())
    sharpe_nom = float(ex_nom.mean() / sd_nom * np.sqrt(MONTHS_PER_YEAR)) if sd_nom > 1e-12 else 0.0
    sharpe_real = float(ex_real.mean() / sd_real * np.sqrt(MONTHS_PER_YEAR)) if sd_real > 1e-12 else 0.0

    roll12_real = (real_eq / real_eq.shift(12) - 1.0).dropna()
    return {
        "start": common[0],
        "end": common[-1],
        "n_months": int(len(common) - 1),
        "nominal_cagr": _cagr_from_months(eq_m),
        "real_cagr": _cagr_from_months(real_eq),
        "inflation_cagr": _cagr_from_months(cpi_rel),
        "nominal_vol": float(nom_r.std(ddof=0) * np.sqrt(MONTHS_PER_YEAR)),
        "real_vol": float(real_r.std(ddof=0) * np.sqrt(MONTHS_PER_YEAR)),
        "sharpe_vs_tbills": sharpe_nom,
        "real_sharpe_vs_real_tbills": sharpe_real,
        "nominal_max_dd_monthly": max_drawdown(eq_m),
        "real_max_dd_monthly": max_drawdown(real_eq),
        "real_underwater_months": _longest_underwater_months(real_eq),
        "real_worst_12m": float(roll12_real.min()) if len(roll12_real) else float("nan"),
    }


def _simulate_monthly_mix(
    monthly_ret: pd.DataFrame,
    weights: Mapping[str, float],
    rebal_december: bool = True,
    cost_bps: float = 2.0,
) -> pd.Series:
    names = list(weights)
    w = np.array([float(weights[k]) for k in names], dtype=np.float64)
    r = monthly_ret[names].to_numpy(dtype=np.float64)
    idx = pd.DatetimeIndex(monthly_ret.index)
    cost = cost_bps / 1e4
    values = w.copy()
    eq = np.empty(len(idx) + 1, dtype=np.float64)
    eq[0] = 1.0
    for t in range(len(idx)):
        values = values * (1.0 + r[t])
        total = float(values.sum())
        if rebal_december and idx[t].month == 12 and t < len(idx) - 1:
            turnover = float(np.abs(w * total - values).sum()) / total
            total *= 1.0 - cost * turnover
            values = w * total
        eq[t + 1] = total
    start_ts = (idx[0] - pd.DateOffset(months=1)).to_period("M").to_timestamp(how="end").normalize()
    return pd.Series(eq, index=pd.DatetimeIndex([start_ts]).append(idx))


def stagflation_1970s_stress(
    french_df: pd.DataFrame,
    cpi_monthly: pd.Series,
    spans: Optional[List[Tuple[str, str, str]]] = None,
) -> pd.DataFrame:
    """Nominal vs real performance of US stocks, T-bills, and 60/40 (stocks/T-bills proxy).

    `french_df` must contain columns Date, mkt (total market return), rf (T-bill return).
    T-bills stand in for bonds before BND/VBMFX (1986) — conservative duration proxy.
    """
    if spans is None:
        spans = [
            ("1968-12 to 1982-08 (stagflation)", STAGFLATION_SPAN[0], STAGFLATION_SPAN[1]),
            ("1926-07 to 2026-10 (full French)", "1926-07-31", "2026-10-31"),
        ]
    df = french_df.copy()
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()
        df = df.set_index("Date")
    df = df.sort_index()
    mkt_col = "mkt" if "mkt" in df.columns else "Mkt"
    mkt_idx = (1.0 + df[mkt_col].astype(float)).cumprod()
    rf_idx = (1.0 + df["rf"].astype(float)).cumprod()
    mkt_m = to_monthly(mkt_idx)
    rf_m = to_monthly(rf_idx)
    monthly = pd.DataFrame({"stocks": mkt_m, "tbills": rf_m}).dropna()

    mixes = [
        ("100% US stocks", {"stocks": 1.0, "tbills": 0.0}),
        ("60/40 stocks/T-bills", {"stocks": 0.6, "tbills": 0.4}),
        ("100% T-bills", {"stocks": 0.0, "tbills": 1.0}),
    ]
    rows = []
    for span_label, start_s, end_s in spans:
        sl = monthly.loc[pd.Timestamp(start_s):pd.Timestamp(end_s)]
        if len(sl) < 12:
            continue
        for mix_label, w in mixes:
            eq_nom = _simulate_monthly_mix(sl, w, rebal_december=True, cost_bps=2.0)
            common = eq_nom.index.intersection(cpi_monthly.index).sort_values()
            if len(common) < 12:
                continue
            em = eq_nom.loc[common] / float(eq_nom.loc[common[0]])
            cm = cpi_monthly.loc[common] / float(cpi_monthly.loc[common[0]])
            real_em = em / cm
            rows.append({
                "period": span_label,
                "start": str(common[0].date()),
                "end": str(common[-1].date()),
                "months": int(len(common) - 1),
                "portfolio": mix_label,
                "nominal_cagr": _cagr_from_months(em),
                "inflation_cagr": _cagr_from_months(cm),
                "real_cagr": _cagr_from_months(real_em),
                "nominal_max_dd": max_drawdown(em),
                "real_max_dd": max_drawdown(real_em),
                "real_underwater_months": _longest_underwater_months(real_em),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Active accumulation (DCA + inflow rebalancing)
# ---------------------------------------------------------------------------

def solve_monthly_irr(cashflows: np.ndarray, tol: float = 1e-10, max_iter: int = 200) -> float:
    """Annualized IRR via pure-numpy bisection on monthly rate r_m.

    cashflows[t] is at month t (t = 0..N); negative = contribution, positive = ending value.
    Bounds r_m so (1 + r_m)^N stays safely inside float64 range (no overflow/underflow).
    Returns NaN if NPV does not change sign over the bracket.
    """
    cf = np.asarray(cashflows, dtype=np.float64)
    n_max = float(max(len(cf) - 1, 1))
    t = np.arange(len(cf), dtype=np.float64)

    def npv(r_m: float) -> float:
        # Factor by scaling exponents around 0 in log space to prevent overflow at extreme rates
        log_d = -t * np.log1p(r_m)
        m = float(np.max(log_d))
        return float(np.sum(cf * np.exp(log_d - m)))

    # Keep |t * ln(1+r_m)| bounded for stability, while still covering [-99%, +500%] annualized
    lo = max(-0.99, float(np.expm1(-600.0 / n_max)))
    hi = min(5.0, float(np.expm1(600.0 / n_max)))
    f_lo, f_hi = npv(lo), npv(hi)
    if not (np.isfinite(f_lo) and np.isfinite(f_hi)) or f_lo * f_hi > 0:
        return float("nan")
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        f_mid = npv(mid)
        if abs(f_mid) < tol or (hi - lo) < tol:
            return float((1.0 + mid) ** MONTHS_PER_YEAR - 1.0)
        if f_lo * f_mid <= 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return float((1.0 + 0.5 * (lo + hi)) ** MONTHS_PER_YEAR - 1.0)


def _inflow_alloc(values: np.ndarray, w: np.ndarray, contrib: float) -> np.ndarray:
    """Allocate a new contribution strictly to underweight sleeves (water-filling shortfall)."""
    if contrib <= 0:
        return np.zeros_like(w)
    target_after = w * (float(values.sum()) + contrib)
    shortfall = np.maximum(0.0, target_after - values)
    s_sum = float(shortfall.sum())
    if s_sum <= 1e-15:
        return w * contrib
    return shortfall / s_sum * contrib


def simulate_accumulation(
    monthly_returns: pd.DataFrame,
    weights: Mapping[str, float],
    initial: float,
    monthly_contrib: float,
    cpi_monthly: Optional[pd.Series] = None,
    mode: str = "inflow_only",
    band: float = 0.05,
    cost_bps: float = 2.0,
    cap_gains_tax: float = 0.0,
) -> Dict[str, object]:
    """Simulate monthly accumulation with inflow rebalancing, optional band sells, or Dec reset.

    Modes:
      - 'inflow_only': direct each month's inflow to underweight sleeves; zero selling.
      - 'inflow_plus_band': inflow-only first; if max |w - w_target| > band, sell back to target.
      - 'annual_december': inflows allocated pro-rata; full rebalance every December.

    When `cpi_monthly` is provided, contributions stay constant in real purchasing power
    (contrib_t = monthly_contrib * cpi_t / cpi_0). Real IRR and real curves are computed on
    CPI-adjusted flows; when `cpi_monthly` is None, real == nominal.
    """
    if mode not in ("inflow_only", "inflow_plus_band", "annual_december"):
        raise ValueError(f"unsupported mode: {mode!r}")
    names = list(weights)
    w = np.array([float(weights[k]) for k in names], dtype=np.float64)
    if abs(w.sum() - 1.0) > 1e-9 or (w < 0).any():
        raise ValueError(f"weights must be non-negative and sum to 1, got {dict(weights)}")
    idx = pd.DatetimeIndex(monthly_returns.index)
    if len(idx) < 1:
        raise ValueError("monthly_returns is empty")
    r = monthly_returns[names].to_numpy(dtype=np.float64)
    if not np.isfinite(r).all():
        raise ValueError("monthly_returns contain NaN or inf")

    n = len(idx)
    start_ts = (idx[0] - pd.DateOffset(months=1)).to_period("M").to_timestamp(how="end").normalize()
    full_idx = pd.DatetimeIndex([start_ts]).append(idx)

    if cpi_monthly is not None:
        common = full_idx.intersection(cpi_monthly.index)
        if len(common) != len(full_idx):
            raise ValueError("cpi_monthly must cover all monthly_returns dates and prior month-end")
        cpi_arr = cpi_monthly.loc[full_idx].to_numpy(dtype=np.float64)
        cpi_rel = cpi_arr / cpi_arr[0]
    else:
        cpi_rel = np.ones(n + 1, dtype=np.float64)

    cost = cost_bps / 1e4
    values = w * float(initial)
    basis = values.copy()
    eq_nom = np.empty(n + 1, dtype=np.float64)
    eq_nom[0] = float(values.sum())
    twr_idx = np.empty(n + 1, dtype=np.float64)
    twr_idx[0] = 1.0
    twr_vals = w.copy()

    # Cashflows for money-weighted real IRR (t=0..n)
    cf_real = np.zeros(n + 1, dtype=np.float64)
    cf_real[0] = -float(initial)
    total_contrib_nom = float(initial)
    total_contrib_real = float(initial)

    max_abs_drift = 0.0
    sell_rebalances = 0
    realized_sell_turnover = 0.0
    tax_paid_nom = 0.0
    tax_paid_real = 0.0

    for t in range(n):
        # 1. Market move (pre-inflow)
        values = values * (1.0 + r[t])
        twr_vals = twr_vals * (1.0 + r[t])
        pre_total = float(values.sum())
        twr_total = float(twr_vals.sum())
        if twr_total > 0 and mode == "annual_december" and idx[t].month == 12 and t < n - 1:
            t_turn = float(np.abs(w * twr_total - twr_vals).sum()) / twr_total
            twr_total *= 1.0 - cost * t_turn
            twr_vals = w * twr_total
        twr_idx[t + 1] = twr_total

        # 2. Monthly contribution (real-indexed if cpi_monthly given)
        contrib_t = float(monthly_contrib) * cpi_rel[t + 1]
        if contrib_t > 0:
            if mode == "annual_december":
                alloc = w * contrib_t
            else:
                alloc = _inflow_alloc(values, w, contrib_t)
            values = values + alloc * (1.0 - cost)
            basis = basis + alloc
            cf_real[t + 1] -= contrib_t / cpi_rel[t + 1]
            total_contrib_nom += contrib_t
            total_contrib_real += contrib_t / cpi_rel[t + 1]

        total = float(values.sum())
        # 3. Optional sell rebalance
        do_sell = False
        if total > 0:
            actual_w = values / total
            drift = float(np.max(np.abs(actual_w - w)))
            if mode == "inflow_plus_band" and drift > band:
                do_sell = True
            elif mode == "annual_december" and idx[t].month == 12 and t < n - 1:
                do_sell = True

        if do_sell:
            target_v = w * total
            diff = target_v - values
            sells = np.maximum(0.0, -diff)
            sell_amt = float(sells.sum())
            if sell_amt > 1e-12:
                sell_rebalances += 1
                realized_sell_turnover += sell_amt / total
                # Average-cost-basis gain on sold shares
                tx_tax = 0.0
                for i in range(len(w)):
                    if sells[i] > 0 and values[i] > 0:
                        frac = sells[i] / values[i]
                        sold_basis = basis[i] * frac
                        gain = max(0.0, sells[i] * (1.0 - cost) - sold_basis)
                        tx_tax += gain * cap_gains_tax
                        basis[i] -= sold_basis
                tx_cost = cost * float(np.abs(diff).sum())
                net_total = max(0.0, total - tx_cost - tx_tax)
                tax_paid_nom += tx_tax
                tax_paid_real += tx_tax / cpi_rel[t + 1]
                # Re-add basis for newly purchased shares
                new_values = w * net_total
                buys = np.maximum(0.0, diff)
                b_sum = float(buys.sum())
                if b_sum > 0:
                    basis = basis + buys * (max(0.0, float(buys.sum()) - tx_cost - tx_tax) / b_sum)
                values = new_values
                total = net_total

        if total > 0:
            max_abs_drift = max(max_abs_drift, float(np.max(np.abs(values / total - w))))
        eq_nom[t + 1] = total

    eq_real = eq_nom / cpi_rel
    cf_real[-1] += eq_real[-1]
    real_irr = solve_monthly_irr(cf_real)
    twr_real = twr_idx / cpi_rel
    real_mult = float(eq_real[-1] / total_contrib_real) if total_contrib_real > 0 else float("nan")

    # Drawdown of real account value (note: inflows cushion balance DD; TWR DD shows pure market DD)
    eq_real_s = pd.Series(eq_real, index=full_idx, name="equity_real")
    twr_real_s = pd.Series(twr_real, index=full_idx, name="twr_real")

    return {
        "equity_nominal": pd.Series(eq_nom, index=full_idx, name="equity_nominal"),
        "equity_real": eq_real_s,
        "twr_real": twr_real_s,
        "total_contrib_nominal": total_contrib_nom,
        "total_contrib_real": total_contrib_real,
        "final_nominal": float(eq_nom[-1]),
        "final_real": float(eq_real[-1]),
        "real_multiple": real_mult,
        "real_irr": real_irr,
        "twr_real_cagr": _cagr_from_months(twr_real_s),
        "max_drawdown_real": max_drawdown(eq_real_s),
        "twr_max_drawdown_real": max_drawdown(twr_real_s),
        "max_abs_drift": max_abs_drift,
        "sell_rebalances": int(sell_rebalances),
        "realized_sell_turnover": realized_sell_turnover,
        "tax_paid_nominal": tax_paid_nom,
        "tax_paid_real": tax_paid_real,
    }


def rolling_accumulation_windows(
    monthly_returns: pd.DataFrame,
    weights: Mapping[str, float],
    cpi_monthly: pd.Series,
    horizon_years: int = 10,
    initial: float = 10_000.0,
    monthly_contrib: float = 1_000.0,
    mode: str = "inflow_only",
    band: float = 0.05,
    cost_bps: float = 2.0,
    cap_gains_tax: float = 0.0,
) -> pd.DataFrame:
    """Run every rolling `horizon_years` accumulation window across available history."""
    n_win = horizon_years * MONTHS_PER_YEAR
    idx = pd.DatetimeIndex(monthly_returns.index)
    rows = []
    for i in range(len(idx) - n_win + 1):
        sl = monthly_returns.iloc[i:i + n_win]
        res = simulate_accumulation(
            sl, weights, initial=initial, monthly_contrib=monthly_contrib,
            cpi_monthly=cpi_monthly, mode=mode, band=band, cost_bps=cost_bps,
            cap_gains_tax=cap_gains_tax,
        )
        rows.append({
            "start": idx[i].date(),
            "end": idx[i + n_win - 1].date(),
            "real_irr": res["real_irr"],
            "real_multiple": res["real_multiple"],
            "twr_real_cagr": res["twr_real_cagr"],
            "max_drawdown_real": res["max_drawdown_real"],
            "twr_max_drawdown_real": res["twr_max_drawdown_real"],
            "max_abs_drift": res["max_abs_drift"],
            "sell_rebalances": res["sell_rebalances"],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Asset location & bond vehicle comparison
# ---------------------------------------------------------------------------

@dataclass
class _Sleeve:
    value: float
    basis: float


def _sim_two_account(
    us_ret: pd.DataFrame,
    bond_tax_ret: pd.DataFrame,
    bond_adv_ret: pd.DataFrame,
    stock_weight: float,
    tax_adv_share: float,
    ord_rate: float,
    lt_rate: float,
    bond_tax_dist_rate: float,
    trad_withdrawal_rate: float,
    cost_bps: float,
) -> Dict[str, float]:
    """Daily after-tax simulation of a combined taxable + tax-advantaged portfolio.

    All 4 strategies start with $1.00 of AFTER-TAX purchasing power:
      - `1 - tax_adv_share` in taxable.
      - `tax_adv_share` after-tax in tax-advantaged (gross balance = `tax_adv_share / (1 - trad_withdrawal_rate)`).
    This enforces the textbook Roth == Traditional equivalence when entry and exit tax rates match,
    and ensures all strategies maintain the exact same after-tax stock/bond allocation.

    Prioritizes bonds inside the tax-advantaged account first; overflow bonds go into the
    taxable bond vehicle (BND or muni VTEB/VWITX). Rebalances each December without illegal
    cross-account transfers: swaps inside tax-advantaged first (0 tax), then inside taxable
    if combined after-tax weights still deviate from target (average-basis LT cap-gains tax).
    """
    idx = pd.DatetimeIndex(us_ret.index)
    n = len(idx)
    cost = cost_bps / 1e4
    b_target = 1.0 - stock_weight
    adv_keep = 1.0 - trad_withdrawal_rate

    # Day-0 placement in AFTER-TAX dollar terms: bonds into tax-advantaged first
    b_adv_net = min(b_target, tax_adv_share)
    s_adv_net = max(0.0, tax_adv_share - b_adv_net)
    b_tax = max(0.0, b_target - b_adv_net)
    s_tax = max(0.0, stock_weight - s_adv_net)

    # Gross balance inside tax-advantaged account (scaled by 1/(1 - trad_rate) for pre-tax Trad)
    sa = _Sleeve(s_adv_net / adv_keep, s_adv_net / adv_keep)
    ba = _Sleeve(b_adv_net / adv_keep, b_adv_net / adv_keep)
    st = _Sleeve(s_tax, s_tax)
    bt = _Sleeve(b_tax, b_tax)

    up = us_ret["price"].to_numpy(dtype=np.float64)
    ud = us_ret["div_yield"].to_numpy(dtype=np.float64)
    bp_t = bond_tax_ret["price"].to_numpy(dtype=np.float64)
    bd_t = bond_tax_ret["div_yield"].to_numpy(dtype=np.float64)
    bp_a = bond_adv_ret["price"].to_numpy(dtype=np.float64)
    bd_a = bond_adv_ret["div_yield"].to_numpy(dtype=np.float64)

    dist_tax_paid = 0.0
    rebal_tax_paid = 0.0
    is_dec_end = np.zeros(n, dtype=bool)
    if n > 1:
        is_dec_end[:-1] = (idx.month[:-1] == 12) & (idx.year[1:] != idx.year[:-1])

    for t in range(n):
        # Tax-advantaged account (zero annual distribution tax)
        sa.value = sa.value * (1.0 + up[t] + ud[t])
        ba.value = ba.value * (1.0 + bp_a[t] + bd_a[t])

        # Taxable stock sleeve (qualified dividends taxed at lt_rate, reinvested into basis)
        div_s = st.value * ud[t]
        st.value = st.value * (1.0 + up[t]) + div_s * (1.0 - lt_rate)
        st.basis += div_s * (1.0 - lt_rate)
        dist_tax_paid += div_s * lt_rate

        # Taxable bond sleeve (BND taxed at ord_rate; muni taxed at 0)
        div_b = bt.value * bd_t[t]
        bt.value = bt.value * (1.0 + bp_t[t]) + div_b * (1.0 - bond_tax_dist_rate)
        bt.basis += div_b * (1.0 - bond_tax_dist_rate)
        dist_tax_paid += div_b * bond_tax_dist_rate

        if is_dec_end[t]:
            # Balance on combined AFTER-TAX dollar weights (tax-advantaged scaled by adv_keep)
            total_net = (sa.value + ba.value) * adv_keep + st.value + bt.value
            if total_net <= 0:
                continue
            want_s_net = stock_weight * total_net
            cur_s_net = sa.value * adv_keep + st.value
            delta_s_net = want_s_net - cur_s_net  # >0 means buy stocks / sell bonds

            # Step 1: rebalance inside tax-advantaged first (0 tax)
            if delta_s_net > 0:
                move_net = min(delta_s_net, ba.value * adv_keep)
                if move_net > 1e-12:
                    move_gross = move_net / adv_keep
                    ba.value -= move_gross
                    sa.value += move_gross * (1.0 - 2.0 * cost)
                    delta_s_net -= move_net
            elif delta_s_net < 0:
                move_net = min(-delta_s_net, sa.value * adv_keep)
                if move_net > 1e-12:
                    move_gross = move_net / adv_keep
                    sa.value -= move_gross
                    ba.value += move_gross * (1.0 - 2.0 * cost)
                    delta_s_net += move_net

            # Step 2: remainder rebalanced inside taxable account (LT cap gains tax)
            if delta_s_net > 1e-12 and bt.value > 1e-12:
                sell = min(delta_s_net, bt.value)
                frac = sell / bt.value
                sold_basis = bt.basis * frac
                proceeds = sell * (1.0 - cost)
                tax = max(0.0, proceeds - sold_basis) * lt_rate
                rebal_tax_paid += tax
                bt.value -= sell
                bt.basis -= sold_basis
                buy = max(0.0, proceeds - tax) * (1.0 - cost)
                st.value += buy
                st.basis += buy
            elif delta_s_net < -1e-12 and st.value > 1e-12:
                sell = min(-delta_s_net, st.value)
                frac = sell / st.value
                sold_basis = st.basis * frac
                proceeds = sell * (1.0 - cost)
                tax = max(0.0, proceeds - sold_basis) * lt_rate
                rebal_tax_paid += tax
                st.value -= sell
                st.basis -= sold_basis
                buy = max(0.0, proceeds - tax) * (1.0 - cost)
                bt.value += buy
                bt.basis += buy

    # Final liquidation: taxable sleeves pay LT cap-gains tax; Trad pays trad_withdrawal_rate
    tax_s_gain = max(0.0, st.value - st.basis)
    tax_b_gain = max(0.0, bt.value - bt.basis)
    final_taxable_tax = (tax_s_gain + tax_b_gain) * lt_rate
    final_taxable_net = (st.value + bt.value) - final_taxable_tax

    adv_gross = sa.value + ba.value
    final_adv_tax = adv_gross * trad_withdrawal_rate
    final_adv_net = adv_gross - final_adv_tax

    final_net = final_taxable_net + final_adv_net
    years = (idx[-1] - idx[0]).days / DAYS_PER_YEAR

    cagr_after_tax = float(final_net ** (1.0 / years) - 1.0)
    # Normalize gross pre-tax ending value by gross starting capital (Trad holds 1/adv_keep gross per after-tax dollar).
    initial_pretax = (1.0 - tax_adv_share) + tax_adv_share / adv_keep
    final_pretax = sa.value + ba.value + st.value + bt.value
    cagr_pretax = float((final_pretax / initial_pretax) ** (1.0 / years) - 1.0)

    return {
        "final_pretax": final_pretax,
        "final_after_tax": final_net,
        "cagr_pretax": cagr_pretax,
        "cagr_after_tax": cagr_after_tax,
        "cagr_after_tax_equiv": cagr_after_tax,
        "dist_tax_paid": dist_tax_paid,
        "rebal_tax_paid": rebal_tax_paid,
        "final_liq_tax": final_taxable_tax + final_adv_tax,
        "adv_bonds_init": b_adv_net,
        "taxable_bonds_init": b_tax,
    }


def compare_asset_location(
    us_ret: pd.DataFrame,
    bond_ret: pd.DataFrame,
    muni_ret: pd.DataFrame,
    stock_weight: float = 0.70,
    tax_adv_share: float = 0.30,
    ord_rate: float = 0.24,
    lt_rate: float = 0.15,
    cost_bps: float = 2.0,
) -> pd.DataFrame:
    """Compare 4 asset-location implementations for one (stock_weight, tax_adv_share).

    All 3 return frames must have columns ['price', 'div_yield'] indexed by Date.
    """
    common = us_ret.index.intersection(bond_ret.index).intersection(muni_ret.index).sort_values()
    if len(common) < 252:
        raise ValueError("need at least 1 year of overlapping daily data for asset location")
    u = us_ret.loc[common]
    b = bond_ret.loc[common]
    m = muni_ret.loc[common]

    specs = [
        ("naive_taxable_bnd", b, b, 0.0, ord_rate, 0.0),
        ("taxable_muni_vteb", m, m, 0.0, 0.0, 0.0),
        ("located_roth_bonds", m, b, tax_adv_share, 0.0, 0.0),
        ("located_trad_bonds", m, b, tax_adv_share, 0.0, ord_rate),
    ]
    rows = []
    for name, b_tax_df, b_adv_df, adv_sh, b_dist_rate, trad_rate in specs:
        res = _sim_two_account(
            u, b_tax_df, b_adv_df,
            stock_weight=stock_weight,
            tax_adv_share=adv_sh,
            ord_rate=ord_rate,
            lt_rate=lt_rate,
            bond_tax_dist_rate=b_dist_rate,
            trad_withdrawal_rate=trad_rate,
            cost_bps=cost_bps,
        )
        rows.append({
            "strategy": name,
            "stock_weight": stock_weight,
            "tax_adv_share": tax_adv_share,
            "start": str(common[0].date()),
            "end": str(common[-1].date()),
            **res,
        })
    df = pd.DataFrame(rows)
    base_cagr = float(df.loc[df["strategy"] == "naive_taxable_bnd", "cagr_after_tax_equiv"].iloc[0])
    df["bps_vs_naive"] = (df["cagr_after_tax_equiv"] - base_cagr) * 10_000.0
    return df


# ---------------------------------------------------------------------------
# 4. Structural international tail-risk stress test
# ---------------------------------------------------------------------------

def _rolling_cagr_stats(monthly_eq: pd.Series, years: int) -> Dict[str, float]:
    n = years * MONTHS_PER_YEAR
    if len(monthly_eq) <= n:
        return {"n_windows": 0, "min": float("nan"), "p10": float("nan"), "median": float("nan"), "pct_neg": float("nan")}
    vals = monthly_eq.to_numpy(dtype=np.float64)
    cagrs = (vals[n:] / vals[:-n]) ** (1.0 / years) - 1.0
    return {
        "n_windows": int(len(cagrs)),
        "min": float(np.min(cagrs)),
        "p10": float(np.percentile(cagrs, 10)),
        "median": float(np.median(cagrs)),
        "pct_neg": float(np.mean(cagrs < 0.0)),
    }


def international_tail_analysis(
    us_spliced: pd.DataFrame,
    intl_spliced: pd.DataFrame,
    bond_spliced: pd.DataFrame,
    cpi_monthly: pd.Series,
    foreign_closes: Mapping[str, pd.Series],
    french_us_index: pd.Series,
    stock_weights: Tuple[float, ...] = (0.70, 0.60),
    intl_shares: Tuple[float, ...] = (0.0, 0.20, 0.30, 0.40),
    cost_bps: float = 2.0,
) -> Dict[str, pd.DataFrame]:
    """Part A: real-return impact of 0-40% intl inside 70/30 and 60/40 mixes (1996-2026).
    Part B: single-country 10y/20y rolling CAGR tail risk across 8 markets vs equal-weight basket.
    """
    # --- Part A ---
    start_a = max(us_spliced.index[0], intl_spliced.index[0], bond_spliced.index[0])
    daily = pd.DataFrame({
        "us": us_spliced["total"],
        "intl": intl_spliced["total"],
        "bonds": bond_spliced["total"],
    }).loc[start_a:].dropna()
    monthly_a = pd.DataFrame({
        k: to_monthly((1.0 + daily[k]).cumprod()) for k in ("us", "intl", "bonds")
    }).dropna()
    part_a_rows = []
    for sw in stock_weights:
        bw = 1.0 - sw
        base_real_cagr = None
        for ish in intl_shares:
            w = {"us": sw * (1.0 - ish), "intl": sw * ish, "bonds": bw}
            eq_nom = _simulate_monthly_mix(monthly_a, w, rebal_december=True, cost_bps=cost_bps)
            common = eq_nom.index.intersection(cpi_monthly.index).sort_values()
            em = eq_nom.loc[common] / float(eq_nom.loc[common[0]])
            cm = cpi_monthly.loc[common] / float(cpi_monthly.loc[common[0]])
            real_em = em / cm
            rc = _cagr_from_months(real_em)
            if ish == 0.0:
                base_real_cagr = rc
            r10 = _rolling_cagr_stats(real_em, 10)
            part_a_rows.append({
                "mix": f"{int(round(sw * 100))}/{int(round(bw * 100))}",
                "intl_share_of_stocks": ish,
                "start": str(common[0].date()),
                "end": str(common[-1].date()),
                "nominal_cagr": _cagr_from_months(em),
                "real_cagr": rc,
                "bps_vs_0pct_intl": (rc - base_real_cagr) * 10_000.0 if base_real_cagr is not None else 0.0,
                "real_max_dd": max_drawdown(real_em),
                "worst_10y_real_cagr": r10["min"],
                "p10_10y_real_cagr": r10["p10"],
            })
    part_a = pd.DataFrame(part_a_rows)

    # --- Part B ---
    series_map: Dict[str, pd.Series] = {"US": french_us_index.astype(float)}
    for name, s in foreign_closes.items():
        series_map[name] = s.astype(float)

    part_b_rows = []
    monthly_eqs: Dict[str, pd.Series] = {}
    for mkt, px in series_map.items():
        eq_m = _month_end_levels(px)
        eq_m = eq_m / float(eq_m.iloc[0])
        monthly_eqs[mkt] = eq_m
        r10 = _rolling_cagr_stats(eq_m, 10)
        r20 = _rolling_cagr_stats(eq_m, 20)
        part_b_rows.append({
            "market": mkt,
            "return_type": "total" if mkt in TOTAL_RETURN_MARKETS else "price_only",
            "start": str(eq_m.index[0].date()),
            "end": str(eq_m.index[-1].date()),
            "full_cagr": _cagr_from_months(eq_m),
            "max_dd_monthly": max_drawdown(eq_m),
            "r10_windows": r10["n_windows"],
            "r10_min": r10["min"],
            "r10_p10": r10["p10"],
            "r10_median": r10["median"],
            "r10_pct_neg": r10["pct_neg"],
            "r20_min": r20["min"],
            "r20_median": r20["median"],
        })

    # Equal-weight basket over common overlap (monthly rebalanced proxy = mean monthly return)
    rets_dict = {k: (v / v.shift(1) - 1.0).iloc[1:] for k, v in monthly_eqs.items()}
    common_rets = pd.DataFrame(rets_dict).dropna()
    if len(common_rets) > 12:
        ew_r = common_rets.mean(axis=1)
        ew_eq = pd.concat([
            pd.Series([1.0], index=[(common_rets.index[0] - pd.DateOffset(months=1)).to_period("M").to_timestamp(how="end").normalize()]),
            (1.0 + ew_r).cumprod(),
        ])
        r10 = _rolling_cagr_stats(ew_eq, 10)
        r20 = _rolling_cagr_stats(ew_eq, 20)
        part_b_rows.append({
            "market": "EqualWeight_Basket",
            "return_type": "mixed (2 total, 6 price)",
            "start": str(ew_eq.index[0].date()),
            "end": str(ew_eq.index[-1].date()),
            "full_cagr": _cagr_from_months(ew_eq),
            "max_dd_monthly": max_drawdown(ew_eq),
            "r10_windows": r10["n_windows"],
            "r10_min": r10["min"],
            "r10_p10": r10["p10"],
            "r10_median": r10["median"],
            "r10_pct_neg": r10["pct_neg"],
            "r20_min": r20["min"],
            "r20_median": r20["median"],
        })

    part_b = pd.DataFrame(part_b_rows)
    return {"part_a_mixes": part_a, "part_b_markets": part_b}
