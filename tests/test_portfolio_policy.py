"""Unit tests for src/portfolio_policy.py."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.portfolio_policy import (
    compare_asset_location,
    international_tail_analysis,
    simulate_accumulation,
    solve_monthly_irr,
    to_real_monthly,
)


def _month_ends(start: str, periods: int) -> pd.DatetimeIndex:
    return pd.date_range(start=start, periods=periods, freq="ME")


def test_to_real_monthly_exact_constant_inflation() -> None:
    idx = _month_ends("2020-01-31", 13)
    nom_m = (1.10) ** (1 / 12) - 1.0
    inf_m = (1.03) ** (1 / 12) - 1.0
    eq = pd.Series((1.0 + nom_m) ** np.arange(13), index=idx)
    cpi = pd.Series(100.0 * (1.0 + inf_m) ** np.arange(13), index=idx)

    real = to_real_monthly(eq, cpi)
    assert len(real) == 13
    assert real.iloc[0] == pytest.approx(1.0)
    assert real.iloc[-1] == pytest.approx(1.10 / 1.03, rel=1e-9)

    # No look-ahead: changing future CPI does not alter earlier real values
    cpi_mod = cpi.copy()
    cpi_mod.iloc[-1] *= 2.0
    real_mod = to_real_monthly(eq, cpi_mod)
    pd.testing.assert_series_equal(real.iloc[:-1], real_mod.iloc[:-1])


def test_solve_monthly_irr_exact_constant_rate() -> None:
    annual_rate = 0.08
    r_m = (1.0 + annual_rate) ** (1.0 / 12.0) - 1.0
    bal = 10_000.0
    cfs = [-bal]
    for _ in range(119):
        bal = bal * (1.0 + r_m) + 1_000.0
        cfs.append(-1_000.0)
    bal = bal * (1.0 + r_m)
    cfs.append(bal)
    assert solve_monthly_irr(np.array(cfs)) == pytest.approx(annual_rate, abs=1e-6)


def test_inflow_only_avoids_sells_and_reduces_drift() -> None:
    idx = _month_ends("2020-01-31", 36)
    # Asset A climbs strongly, Asset B stays flat -> pro-rata drifts sharply, inflow_only mitigates
    rets = pd.DataFrame({"a": 0.02, "b": 0.0}, index=idx)
    w = {"a": 0.5, "b": 0.5}
    inflow = simulate_accumulation(
        rets, w, initial=10_000.0, monthly_contrib=1_000.0,
        mode="inflow_only", cost_bps=0.0,
    )
    annual = simulate_accumulation(
        rets, w, initial=10_000.0, monthly_contrib=1_000.0,
        mode="annual_december", cost_bps=0.0,
    )
    assert inflow["sell_rebalances"] == 0
    assert inflow["realized_sell_turnover"] == 0.0
    assert annual["sell_rebalances"] >= 1
    assert inflow["max_abs_drift"] < 0.05


def test_accumulation_real_irr_and_zero_contrib_match() -> None:
    idx = _month_ends("2020-01-31", 24)
    r_m = (1.12) ** (1.0 / 12.0) - 1.0
    rets = pd.DataFrame({"a": r_m, "b": r_m}, index=idx)
    res_zero = simulate_accumulation(
        rets, {"a": 0.6, "b": 0.4}, initial=10_000.0, monthly_contrib=0.0,
        mode="inflow_only", cost_bps=0.0,
    )
    assert res_zero["real_irr"] == pytest.approx(0.12, abs=1e-6)
    assert res_zero["final_nominal"] == pytest.approx(10_000.0 * (1.12 ** 2), rel=1e-9)

    res_dca = simulate_accumulation(
        rets, {"a": 0.6, "b": 0.4}, initial=10_000.0, monthly_contrib=500.0,
        mode="inflow_only", cost_bps=0.0,
    )
    assert res_dca["real_irr"] == pytest.approx(0.12, abs=1e-6)


def _synth_daily(start: str, n: int, price_daily: float, div_daily: float) -> pd.DataFrame:
    idx = pd.bdate_range(start=start, periods=n)
    return pd.DataFrame({"price": price_daily, "div_yield": div_daily, "total": price_daily + div_daily}, index=idx)


def test_asset_location_tax_ordering_and_zero_tax_identity() -> None:
    us = _synth_daily("2010-01-04", 1000, 0.0003, 0.00008)
    bond = _synth_daily("2010-01-04", 1000, 0.0, 0.00020)
    muni = _synth_daily("2010-01-04", 1000, 0.0, 0.00016)  # lower nominal yield, tax-free

    res = compare_asset_location(us, bond, muni, stock_weight=0.70, tax_adv_share=0.30, ord_rate=0.24, lt_rate=0.15)
    by_name = res.set_index("strategy")["cagr_after_tax_equiv"]
    # Bonds in Roth (0% tax on higher taxable yield) must strictly beat naive taxable BND
    assert by_name["located_roth_bonds"] > by_name["naive_taxable_bnd"]
    # Trad equivalence theorem: when withdrawal tax == 24%, Trad equiv matches Roth
    assert by_name["located_trad_bonds"] == pytest.approx(by_name["located_roth_bonds"], abs=1e-6)

    # Zero tax: identical assets yield identical CAGR across location variants and match pre-tax CAGR
    res_zero = compare_asset_location(us, bond, bond, stock_weight=0.70, tax_adv_share=0.30, ord_rate=0.0, lt_rate=0.0)
    cagrs = res_zero["cagr_after_tax_equiv"].to_numpy()
    assert np.allclose(cagrs, cagrs[0], atol=1e-9)
    assert np.allclose(res_zero["cagr_pretax"].to_numpy(), cagrs, atol=1e-9)


def test_trad_pretax_cagr_normalized_by_gross_initial_balance() -> None:
    # Identical pure-price assets (0 dividends -> zero annual tax drag): Trad gross pre-tax CAGR must match Roth.
    pure_px = _synth_daily("2010-01-04", 1000, 0.0003, 0.0)
    res = compare_asset_location(
        pure_px, pure_px, pure_px,
        stock_weight=0.70, tax_adv_share=0.50, ord_rate=0.24, lt_rate=0.15, cost_bps=0.0,
    )
    by_name = res.set_index("strategy")["cagr_pretax"]
    assert by_name["located_trad_bonds"] == pytest.approx(by_name["located_roth_bonds"], abs=1e-9)
    assert by_name["located_trad_bonds"] == pytest.approx(by_name["naive_taxable_bnd"], abs=1e-9)


def test_international_tail_basket_reduces_worst_case() -> None:
    idx = pd.bdate_range("1995-01-02", periods=252 * 15)
    n = len(idx)
    # One market crashes in first 10y, another rallies; equal-weight basket avoids worst tail
    r_a = np.full(n, 0.0003)
    r_a[:252 * 10] = -0.0003
    r_b = np.full(n, -0.0001)
    r_b[:252 * 10] = 0.0005
    px_a = pd.Series((1.0 + r_a).cumprod(), index=idx)
    px_b = pd.Series((1.0 + r_b).cumprod(), index=idx)
    us_df = pd.DataFrame({"total": r_a}, index=idx)
    intl_df = pd.DataFrame({"total": r_b}, index=idx)
    bond_df = pd.DataFrame({"total": np.full(n, 0.0001)}, index=idx)
    m_idx = pd.date_range("1994-12-31", "2020-12-31", freq="ME")
    cpi = pd.Series(100.0 * (1.002 ** np.arange(len(m_idx))), index=m_idx)

    out = international_tail_analysis(
        us_df, intl_df, bond_df, cpi,
        foreign_closes={"MktB": px_b}, french_us_index=px_a,
    )
    b = out["part_b_markets"].set_index("market")
    worst_single = min(b.loc["US", "r10_min"], b.loc["MktB", "r10_min"])
    assert b.loc["EqualWeight_Basket", "r10_min"] > worst_single
