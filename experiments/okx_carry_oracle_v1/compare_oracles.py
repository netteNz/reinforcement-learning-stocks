"""Dev-only head-to-head oracle comparison on Hyperliquid execution (holdout locked).

Compares OKX (`0d`), Hyperliquid (`0d`), Binance (`0d`), and Binance (`1d`-delayed) signals
on both:
  - Matched 3-way HL-eligible coin-days (`OKX & BN & HL-eligible`)
  - Operational universe (each oracle's own HL-eligible coverage)

at `10 bp` RT (`2.5/2.5`) and `19 bp` RT (`4.5/5.0`). Reports global `DSR(38)`, Rank IC,
realized BTC beta, cross-venue score correlations, yearly breakdown (`2023`, `2024`,
`2025 Jan-Oct`), and pre-registered Gates 1-3 using execution-date-aligned paired
Newey-West `t` (`lags=21`).

Usage:
    python -m experiments.okx_carry_oracle_v1.compare_oracles
    python -m experiments.okx_carry_oracle_v1.compare_oracles --smoke --out-dir <path>
"""

from __future__ import annotations

import argparse
import dataclasses
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from experiments.crypto_carry_v1.spec import (
    MIN_PRIOR_BARS,
    compute_forward_total_return,
    compute_realized_return,
)
from experiments.crypto_carry_v2.spec import (
    LONG_BLOCK_COL,
    RAW_VOL_COL,
    attach_causal_risk_columns,
)
from experiments.crypto_carry_v3.spec import (
    BETA_30_COL,
    HEDGE_SYMBOL,
    CryptoCarryV3Spec,
    attach_causal_btc_betas,
)
from experiments.hyperliquid_carry_v1.cross_venue_check import (
    COSTS,
    delay_returns,
    purge_holdout_priced,
)
from experiments.hyperliquid_carry_v1.spec import (
    MIN_AVG_QUOTE_VOL_30D,
    HyperliquidCarryV1Spec,
)
from experiments.okx_carry_oracle_v1.spec import (
    HOLDOUT_START,
    N_TRIALS_TOTAL,
    OkxCarryOracleV1Spec,
    _build_synthetic_cross_venue_panel,
    merge_okx_onto_hl,
)
from src.research.contract import REALIZED_RETURN_COL
from src.research.display import _safe_box
from src.research.progress import sweep_progress
from src.research.validation import (
    cross_sectional_rank_ic,
    deflated_sharpe_ratio,
    enforce_holdout_vault,
    long_short_bucket_metrics,
    newey_west_t,
)

DEFAULT_OUT_DIR = Path(__file__).resolve().parent
KEYS = ["timestamp", "symbol"]
OKX_VARIANTS = ("carry", "carry_basis")
HL_VARIANTS = ("carry", "carry_basis")
BN_VARIANTS = ("carry", "carry_basis", "carry_taker")
BN_DELAY_VARIANTS = ("carry_basis", "carry_taker")
DEV_YEARS = (2023, 2024, 2025)
PERIODS_PER_YEAR = 365.0


def extract_portfolio_returns(weights_df: pd.DataFrame, *, delay_days: int = 0) -> pd.Series:
    """Deduplicate per-symbol `weights_df` to one net return per execution UTC date.

    When `delay_days > 0`, `delay_returns` places the return realized over `(D+d, D+d+1]`
    on signal row `timestamp=D`. Shifting by `+delay_days` aligns every return series onto
    the exact calendar interval `(exec_ts, exec_ts+1]` so shared market shocks cancel in
    paired Newey-West differences.
    """
    if weights_df.empty:
        return pd.Series(dtype=np.float64, name="port_net_ret")
    daily = (
        weights_df[["timestamp", "port_net_ret"]]
        .drop_duplicates(subset=["timestamp"], keep="first")
        .copy()
    )
    daily["timestamp"] = pd.to_datetime(daily["timestamp"], utc=True)
    daily = daily.dropna(subset=["port_net_ret"])
    daily["exec_timestamp"] = daily["timestamp"] + pd.Timedelta(days=delay_days)
    return (
        daily.set_index("exec_timestamp")["port_net_ret"]
        .astype(np.float64)
        .sort_index()
    )


def aligned_paired_newey_west_t(
    series_a: pd.Series,
    series_b: pd.Series,
    *,
    lags: int = 21,
) -> tuple[float, int]:
    """Compute paired Newey-West t-stat on intersecting execution timestamps."""
    aligned = pd.concat([series_a.rename("a"), series_b.rename("b")], axis=1).dropna()
    if len(aligned) < 2:
        return float("nan"), int(len(aligned))
    diff = aligned["a"] - aligned["b"]
    return float(newey_west_t(diff, lags=lags)), int(len(aligned))


def compute_realized_btc_beta(port_rets: pd.Series, btc_rets: pd.Series) -> float:
    """Realized OLS beta of portfolio net returns vs HL BTC-USD returns on execution date."""
    aligned = pd.concat([port_rets.rename("p"), btc_rets.rename("b")], axis=1).dropna()
    if len(aligned) < 2:
        return float("nan")
    var_b = float(aligned["b"].var(ddof=1))
    if not (np.isfinite(var_b) and var_b > 1e-12):
        return float("nan")
    cov = float(aligned["p"].cov(aligned["b"]))
    return float(cov / var_b)


def _scores_from_full_panel(
    spec: Any,
    full_panel: pd.DataFrame,
    variants: tuple[str, ...],
    *,
    holdout_start: str = HOLDOUT_START,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute purged dev panel and per-variant causal scores on dev rows only."""
    cfg = spec.default_configs(smoke=False)[0]
    dev_panel, _ = enforce_holdout_vault(full_panel, holdout_start)
    dev_panel = dev_panel.reset_index(drop=True)
    purged = purge_holdout_priced(dev_panel, full_panel)
    features = spec.compute_features(dev_panel, cfg)
    scores = dev_panel[KEYS].copy()
    no_train = features.iloc[:0]
    for variant in variants:
        v_cfg = dataclasses.replace(cfg, params={"name": variant, "variant": variant})
        scores[variant] = spec.fit_predict(no_train, pd.Series(dtype=float), features, v_cfg)
    return purged, scores


def mask_bn_to_hl_eligibility(hl_panel: pd.DataFrame, bn_scores: pd.DataFrame) -> pd.DataFrame:
    """Merge Binance scores onto HL rows and mask scores where HL lacks liquidity/history.

    Unscored rows stay in the returned frame so rolling-off 3d tranches continue earning
    real Hyperliquid `realized_return` and `btc_beta_30d`.
    """
    base = hl_panel.reset_index(drop=True).copy()
    base["_orig_pos"] = np.arange(len(base), dtype=np.int64)
    ordered = base.sort_values(["symbol", "timestamp"], kind="mergesort")
    grp = ordered.groupby("symbol", sort=False)
    hl_bar_num = grp.cumcount() + 1
    hl_qvol_30d = grp["quote_volume"].transform(
        lambda s: pd.to_numeric(s, errors="coerce").rolling(30, min_periods=30).mean()
    )
    hl_elig = (hl_bar_num >= MIN_PRIOR_BARS) & (hl_qvol_30d >= MIN_AVG_QUOTE_VOL_30D)
    elig_map = pd.DataFrame({"_orig_pos": ordered["_orig_pos"].to_numpy(), "_hl_eligible": hl_elig.to_numpy()})

    op_bn = base.merge(elig_map, on="_orig_pos", how="left", validate="one_to_one").drop(columns=["_orig_pos"])
    op_bn = op_bn.merge(bn_scores, on=KEYS, how="left", validate="one_to_one")
    bn_cols = [c for c in BN_VARIANTS if c in op_bn.columns]
    if bn_cols:
        mask = op_bn["_hl_eligible"].fillna(False)
        op_bn[bn_cols] = op_bn[bn_cols].where(mask)
    return op_bn.drop(columns=["_hl_eligible"])


def _prepare_bn_full_panel(bn_raw: pd.DataFrame) -> pd.DataFrame:
    panel = bn_raw.copy()
    panel["timestamp"] = pd.to_datetime(panel["timestamp"], utc=True)
    panel = panel.sort_values(["timestamp", "symbol"], kind="mergesort").reset_index(drop=True)
    panel["fwd_return"] = compute_forward_total_return(panel, horizon_days=1)
    panel[REALIZED_RETURN_COL] = compute_realized_return(panel, horizon_days=1)
    panel = attach_causal_risk_columns(panel)
    panel = attach_causal_btc_betas(panel, windows=(30,), hedge_symbol=HEDGE_SYMBOL)
    return panel


def _prepare_hl_full_panel(hl_raw: pd.DataFrame) -> pd.DataFrame:
    panel = hl_raw.copy()
    panel["timestamp"] = pd.to_datetime(panel["timestamp"], utc=True)
    panel = panel.sort_values(["timestamp", "symbol"], kind="mergesort").reset_index(drop=True)
    panel["fwd_return"] = compute_forward_total_return(panel, horizon_days=1)
    panel[REALIZED_RETURN_COL] = compute_realized_return(panel, horizon_days=1)
    panel = attach_causal_risk_columns(panel)
    panel = attach_causal_btc_betas(panel, windows=(30,), hedge_symbol=HEDGE_SYMBOL)
    return panel


def _series_summary_stats(rets: pd.Series) -> dict[str, float]:
    clean = rets.dropna()
    n = int(len(clean))
    if n < 2:
        return {"n_periods": n, "net_sharpe": float("nan"), "cum_return_net": float("nan"), "max_drawdown": float("nan")}
    arr = clean.to_numpy(dtype=np.float64)
    std = float(arr.std(ddof=1))
    sr = float(arr.mean() / std * math.sqrt(PERIODS_PER_YEAR)) if std > 1e-12 else 0.0
    equity = np.cumprod(1.0 + np.clip(arr, -0.999, None))
    peaks = np.maximum.accumulate(equity)
    max_dd = float(np.min((equity - peaks) / peaks))
    cum_ret = float(equity[-1] - 1.0)
    return {"n_periods": n, "net_sharpe": sr, "cum_return_net": cum_ret, "max_drawdown": max_dd}


def _evaluate_one_job(
    panel: pd.DataFrame,
    *,
    cost_label: str,
    delay_days: int,
    btc_rets: pd.Series,
) -> tuple[dict[str, Any], pd.Series]:
    fee_bps, spread_bps = COSTS[cost_label]
    eff_panel = delay_returns(panel, delay_days) if delay_days > 0 else panel
    metrics, weights_df = long_short_bucket_metrics(
        eff_panel,
        score_col="score",
        target_col=REALIZED_RETURN_COL,
        top_frac=0.20,
        fee_bps=fee_bps,
        spread_bps=spread_bps,
        periods_per_year=PERIODS_PER_YEAR,
        vol_col=RAW_VOL_COL,
        long_block_col=LONG_BLOCK_COL,
        tranche_days=3,
        target_vol_ann=0.15,
        beta_col=BETA_30_COL,
        beta_hedge_symbol=HEDGE_SYMBOL,
        beta_hedge_cap=0.75,
        vol_target_lag=delay_days,
        return_weights=True,
    )
    port_rets = extract_portfolio_returns(weights_df, delay_days=delay_days)
    # Cross-sectional Rank IC always uses unshifted `fwd_return` (never `realized_return`),
    # shifted by `-delay_days` when evaluating a delayed signal on its actual execution bar.
    if delay_days > 0:
        ic_panel = panel.sort_values(["symbol", "timestamp"], kind="mergesort").reset_index(drop=True)
        by_sym = ic_panel.groupby("symbol", sort=False)
        contiguous = (by_sym["timestamp"].shift(-delay_days) - ic_panel["timestamp"]) == pd.Timedelta(days=delay_days)
        ic_panel["fwd_return"] = by_sym["fwd_return"].shift(-delay_days).where(contiguous)
    else:
        ic_panel = panel
    ic = cross_sectional_rank_ic(ic_panel, score_col="score", target_col="fwd_return")
    sr_per_period = float(metrics["net_sharpe"]) / math.sqrt(PERIODS_PER_YEAR)
    dsr_38 = deflated_sharpe_ratio(
        sharpe=sr_per_period,
        n_obs=int(metrics["n_periods"]),
        n_trials=N_TRIALS_TOTAL,
        skew=float(metrics["skew"]),
        kurtosis=float(metrics["kurtosis"]),
    )
    btc_beta = compute_realized_btc_beta(port_rets, btc_rets)
    scored_syms = panel.loc[panel["score"].notna(), "symbol"]
    row = {
        "coin_days": int(len(scored_syms)),
        "coins": int(scored_syms.nunique()),
        "mean_ic": float(ic["mean_ic"]),
        "ic_ir": float(ic["ic_ir"]),
        "dsr_38": float(dsr_38),
        "btc_beta": btc_beta,
        **metrics,
    }
    return row, port_rets


def _compute_score_correlations(matched: pd.DataFrame) -> pd.DataFrame:
    pairs = [
        ("carry_okx", "carry_hl", "okx vs hl (carry)"),
        ("carry_okx", "carry_bn", "okx vs bn (carry)"),
        ("carry_hl", "carry_bn", "hl vs bn (carry)"),
        ("carry_basis_okx", "carry_basis_hl", "okx vs hl (carry_basis)"),
        ("carry_basis_okx", "carry_basis_bn", "okx vs bn (carry_basis)"),
        ("carry_basis_okx", "carry_taker_bn", "okx carry_basis vs bn carry_taker"),
    ]
    rows: list[dict[str, Any]] = []
    for c1, c2, label in pairs:
        if c1 not in matched.columns or c2 not in matched.columns:
            continue
        sub = matched[[c1, c2]].dropna()
        if len(sub) < 3:
            rows.append({"pair": label, "n": len(sub), "pearson": float("nan"), "spearman": float("nan")})
            continue
        rows.append(
            {
                "pair": label,
                "n": int(len(sub)),
                "pearson": float(sub[c1].corr(sub[c2], method="pearson")),
                "spearman": float(sub[c1].corr(sub[c2], method="spearman")),
            }
        )
    return pd.DataFrame(rows)


def _fmt(val: Any, spec: str, default: str = "-") -> str:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return format(f, spec) if math.isfinite(f) else default


def _build_gates_df(
    comp_df: pd.DataFrame,
    yearly_df: pd.DataFrame,
    *,
    universe: str = "matched",
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for variant in OKX_VARIANTS:
        sub_okx_10 = comp_df.loc[
            (comp_df["universe"] == universe)
            & (comp_df["signal"] == "okx")
            & (comp_df["variant"] == variant)
            & (comp_df["cost"] == "10bp")
        ]
        sub_okx_19 = comp_df.loc[
            (comp_df["universe"] == universe)
            & (comp_df["signal"] == "okx")
            & (comp_df["variant"] == variant)
            & (comp_df["cost"] == "19bp")
        ]
        sub_bn10 = comp_df.loc[
            (comp_df["universe"] == universe)
            & (comp_df["signal"] == "binance_delay_1d")
            & (comp_df["variant"] == "carry_taker")
            & (comp_df["cost"] == "10bp")
        ]
        sub_bn19 = comp_df.loc[
            (comp_df["universe"] == universe)
            & (comp_df["signal"] == "binance_delay_1d")
            & (comp_df["variant"] == "carry_taker")
            & (comp_df["cost"] == "19bp")
        ]
        if sub_okx_10.empty or sub_okx_19.empty or sub_bn10.empty or sub_bn19.empty:
            continue

        o10 = sub_okx_10.iloc[0]
        o19 = sub_okx_19.iloc[0]
        b10 = sub_bn10.iloc[0]
        b19 = sub_bn19.iloc[0]

        nw_t_10 = float(o10["nw_t_vs_bn_d1"])
        nw_t_19 = float(o19["nw_t_vs_bn_d1"])
        g1 = bool(
            math.isfinite(o10["net_sharpe"])
            and math.isfinite(b10["net_sharpe"])
            and o10["net_sharpe"] > b10["net_sharpe"]
            and math.isfinite(o19["net_sharpe"])
            and math.isfinite(b19["net_sharpe"])
            and o19["net_sharpe"] > b19["net_sharpe"]
            and math.isfinite(nw_t_10)
            and nw_t_10 >= 1.50
        )
        g2 = bool(math.isfinite(o19["max_drawdown"]) and o19["max_drawdown"] > -0.20)

        yr_sub = yearly_df.loc[
            (yearly_df["universe"] == universe)
            & (yearly_df["signal"] == "okx")
            & (yearly_df["variant"] == variant)
            & (yearly_df["cost"] == "10bp")
        ].set_index("year")
        missing_years: list[int] = []
        years_pos = True
        for yr in DEV_YEARS:
            if yr not in yr_sub.index or int(yr_sub.loc[yr, "n_periods"]) < 2:
                missing_years.append(yr)
                years_pos = False
            elif not (math.isfinite(yr_sub.loc[yr, "net_sharpe"]) and float(yr_sub.loc[yr, "net_sharpe"]) > 0.0):
                years_pos = False
        ic_ok = bool(math.isfinite(o10["mean_ic"]) and float(o10["mean_ic"]) >= 0.015)
        g3 = ic_ok and years_pos
        note = f"missing_years:{','.join(str(y) for y in missing_years)}" if missing_years else "ok"

        rows.append(
            {
                "universe": universe,
                "variant": variant,
                "okx_sr_10bp": float(o10["net_sharpe"]),
                "bn_d1_sr_10bp": float(b10["net_sharpe"]),
                "okx_sr_19bp": float(o19["net_sharpe"]),
                "bn_d1_sr_19bp": float(b19["net_sharpe"]),
                "nw_t_10bp": nw_t_10,
                "nw_t_19bp": nw_t_19,
                "nw_t_10bp_strict_2": bool(math.isfinite(nw_t_10) and nw_t_10 >= 2.00),
                "dsr_38_10bp": float(o10["dsr_38"]),
                "dsr_38_19bp": float(o19["dsr_38"]),
                "okx_max_dd_19bp": float(o19["max_drawdown"]),
                "mean_ic": float(o10["mean_ic"]),
                "gate1_delay_recovery": g1,
                "gate2_drawdown_tail_fix": g2,
                "gate3_signal_stability": g3,
                "all_gates_pass": bool(g1 and g2 and g3),
                "note": note,
            }
        )
    return pd.DataFrame(rows)


def _render_report(
    comp_df: pd.DataFrame,
    yearly_df: pd.DataFrame,
    gates_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    *,
    smoke: bool,
    out_dir: Path,
    console: Console,
) -> None:
    table_box = _safe_box(console)
    mode = "SMOKE (synthetic)" if smoke else "DEV (< 2025-11-01, 2025-10-31 purged)"
    console.print(
        Panel(
            Text(
                f"OKX Carry Oracle Comparison  |  Mode: {mode}  |  Global DSR({N_TRIALS_TOTAL})\n"
                f"Holdout Vault: LOCKED >= {HOLDOUT_START}  |  Artifacts: {out_dir}",
                style="bold white",
            ),
            title="okx_carry_oracle_v1",
            box=table_box,
            border_style="blue",
        )
    )

    for univ in ("matched", "operational"):
        sub = comp_df.loc[comp_df["universe"] == univ].sort_values(
            ["cost", "signal", "variant"], kind="mergesort"
        )
        tbl = Table(box=table_box, header_style="bold cyan")
        tbl.add_column("Cost", no_wrap=True)
        tbl.add_column("Signal", style="bold white", no_wrap=True)
        tbl.add_column("Variant", no_wrap=True)
        tbl.add_column("Coins", justify="right")
        tbl.add_column("Days", justify="right")
        tbl.add_column("IC", justify="right")
        tbl.add_column("Net SR", justify="right")
        tbl.add_column("Max DD", justify="right")
        tbl.add_column("CumRet", justify="right")
        tbl.add_column("Beta", justify="right")
        tbl.add_column(f"DSR({N_TRIALS_TOTAL})", justify="right")
        tbl.add_column("NW-t vs BN1d", justify="right")
        for _, r in sub.iterrows():
            tbl.add_row(
                str(r["cost"]),
                str(r["signal"]),
                str(r["variant"]),
                str(int(r["coins"])),
                str(int(r["n_periods"])),
                _fmt(r["mean_ic"], "+.4f"),
                _fmt(r["net_sharpe"], "+.3f"),
                _fmt(r["max_drawdown"], ".1%"),
                _fmt(r["cum_return_net"], "+.1%"),
                _fmt(r["btc_beta"], "+.3f"),
                _fmt(r["dsr_38"], ".4f"),
                _fmt(r["nw_t_vs_bn_d1"], "+.2f"),
            )
        title = "Matched 3-Way HL-Eligible Coin-Days" if univ == "matched" else "Operational Universe"
        console.print(Panel(tbl, title=title, box=table_box, border_style="cyan"))

    if not corr_df.empty:
        ct = Table(box=table_box, header_style="bold cyan")
        ct.add_column("Score Pair", style="bold white")
        ct.add_column("N", justify="right")
        ct.add_column("Pearson", justify="right")
        ct.add_column("Spearman", justify="right")
        for _, r in corr_df.iterrows():
            ct.add_row(
                str(r["pair"]),
                str(int(r["n"])),
                _fmt(r["pearson"], "+.4f"),
                _fmt(r["spearman"], "+.4f"),
            )
        console.print(Panel(ct, title="Cross-Venue Score Correlation (Matched)", box=table_box, border_style="blue"))

    yr_okx = yearly_df.loc[
        (yearly_df["universe"] == "matched")
        & (yearly_df["signal"].isin(["okx", "binance_delay_1d"]))
        & (yearly_df["cost"] == "10bp")
    ]
    if not yr_okx.empty:
        yt = Table(box=table_box, header_style="bold cyan")
        yt.add_column("Year", style="bold white")
        yt.add_column("Signal")
        yt.add_column("Variant")
        yt.add_column("N", justify="right")
        yt.add_column("Net SR", justify="right")
        yt.add_column("CumRet", justify="right")
        yt.add_column("Max DD", justify="right")
        yt.add_column("BTC Beta", justify="right")
        for _, r in yr_okx.iterrows():
            yt.add_row(
                str(r["label"]),
                str(r["signal"]),
                str(r["variant"]),
                str(int(r["n_periods"])),
                _fmt(r["net_sharpe"], "+.3f"),
                _fmt(r["cum_return_net"], "+.1%"),
                _fmt(r["max_drawdown"], ".1%"),
                _fmt(r["btc_beta"], "+.3f"),
            )
        console.print(Panel(yt, title="Yearly Breakdown (Matched, 10bp RT)", box=table_box, border_style="cyan"))

    if not gates_df.empty:
        gt = Table(box=table_box, header_style="bold cyan")
        gt.add_column("Variant", style="bold white")
        gt.add_column("Gate 1", justify="center")
        gt.add_column("Gate 2", justify="center")
        gt.add_column("Gate 3", justify="center")
        gt.add_column("Overall", justify="center")
        gt.add_column("NW-t 10bp", justify="right")
        gt.add_column("DD 19bp", justify="right")
        gt.add_column("IC", justify="right")
        gt.add_column("Note")
        for _, r in gates_df.iterrows():
            def _badge(flag: bool) -> Text:
                return Text("PASS", style="bold green") if flag else Text("FAIL", style="bold red")
            gt.add_row(
                str(r["variant"]),
                _badge(bool(r["gate1_delay_recovery"])),
                _badge(bool(r["gate2_drawdown_tail_fix"])),
                _badge(bool(r["gate3_signal_stability"])),
                _badge(bool(r["all_gates_pass"])),
                _fmt(r["nw_t_10bp"], "+.2f"),
                _fmt(r["okx_max_dd_19bp"], ".1%"),
                _fmt(r["mean_ic"], "+.4f"),
                str(r["note"]),
            )
        console.print(Panel(gt, title="Pre-Registered Gates (Matched 3-Way)", box=table_box, border_style="green"))


def run_comparison(
    *,
    smoke: bool = False,
    out_dir: Path = DEFAULT_OUT_DIR,
    console: Console | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run full dev-only oracle comparison, write CSVs, and render Rich output."""
    active = console if console is not None else Console()
    okx_spec = OkxCarryOracleV1Spec()
    hl_spec = HyperliquidCarryV1Spec()
    bn_spec = CryptoCarryV3Spec()

    if smoke:
        hl_raw, okx_raw, bn_raw = _build_synthetic_cross_venue_panel()
        hl_full = _prepare_hl_full_panel(hl_raw)
        bn_full = _prepare_bn_full_panel(bn_raw)
        okx_full = merge_okx_onto_hl(hl_raw, okx_raw, holdout_start=HOLDOUT_START)
    else:
        cfg_okx = okx_spec.default_configs(smoke=False)[0]
        cfg_hl = hl_spec.default_configs(smoke=False)[0]
        cfg_bn = bn_spec.default_configs(smoke=False)[0]
        okx_full = okx_spec.load_panel(cfg_okx, smoke=False)
        hl_full = hl_spec.load_panel(cfg_hl, smoke=False)
        bn_full = bn_spec.load_panel(cfg_bn, smoke=False)

    hl_panel, hl_scores = _scores_from_full_panel(hl_spec, hl_full, HL_VARIANTS)
    _, okx_scores = _scores_from_full_panel(okx_spec, okx_full, OKX_VARIANTS)
    _, bn_scores = _scores_from_full_panel(bn_spec, bn_full, BN_VARIANTS)

    # Realized HL BTC-USD total return aligned to execution timestamp t -> (t, t+1].
    btc_slice = hl_panel.loc[hl_panel["symbol"] == HEDGE_SYMBOL, ["timestamp", REALIZED_RETURN_COL]].copy()
    btc_slice["timestamp"] = pd.to_datetime(btc_slice["timestamp"], utc=True)
    btc_rets = (
        btc_slice.drop_duplicates(subset=["timestamp"], keep="last")
        .set_index("timestamp")[REALIZED_RETURN_COL]
        .astype(np.float64)
        .sort_index()
    )

    # Operational panels: each oracle retains its own HL-eligible coverage.
    op_okx = hl_panel.merge(okx_scores, on=KEYS, how="left", validate="one_to_one")
    op_hl = hl_panel.merge(hl_scores, on=KEYS, how="left", validate="one_to_one")
    op_bn = mask_bn_to_hl_eligibility(hl_panel, bn_scores)

    # Matched 3-way HL-eligible coin-days: keep every HL row so held tranches earn real returns.
    matched = (
        hl_panel.merge(
            okx_scores.rename(columns={v: f"{v}_okx" for v in OKX_VARIANTS}),
            on=KEYS,
            how="left",
            validate="one_to_one",
        )
        .merge(
            hl_scores.rename(columns={v: f"{v}_hl" for v in HL_VARIANTS}),
            on=KEYS,
            how="left",
            validate="one_to_one",
        )
        .merge(
            bn_scores.rename(columns={v: f"{v}_bn" for v in BN_VARIANTS}),
            on=KEYS,
            how="left",
            validate="one_to_one",
        )
    )
    three_way_mask = matched[["carry_okx", "carry_hl", "carry_bn"]].notna().all(axis=1)
    matched_score_cols = [
        c
        for c in matched.columns
        if c.endswith(("_okx", "_hl", "_bn"))
    ]
    matched[matched_score_cols] = matched[matched_score_cols].where(three_way_mask)

    corr_df = _compute_score_correlations(matched)

    jobs: list[tuple[str, str, str, str, int, pd.DataFrame]] = []
    for cost_label in COSTS:
        # Matched 3-way universe
        for v in OKX_VARIANTS:
            jobs.append(("matched", "okx", v, cost_label, 0, matched.assign(score=matched[f"{v}_okx"])))
        for v in HL_VARIANTS:
            jobs.append(("matched", "hyperliquid", v, cost_label, 0, matched.assign(score=matched[f"{v}_hl"])))
        for v in BN_VARIANTS:
            jobs.append(("matched", "binance", v, cost_label, 0, matched.assign(score=matched[f"{v}_bn"])))
        for v in BN_DELAY_VARIANTS:
            jobs.append(("matched", "binance_delay_1d", v, cost_label, 1, matched.assign(score=matched[f"{v}_bn"])))

        # Operational universe
        for v in OKX_VARIANTS:
            jobs.append(("operational", "okx", v, cost_label, 0, op_okx.assign(score=op_okx[v])))
        for v in HL_VARIANTS:
            jobs.append(("operational", "hyperliquid", v, cost_label, 0, op_hl.assign(score=op_hl[v])))
        for v in BN_VARIANTS:
            jobs.append(("operational", "binance", v, cost_label, 0, op_bn.assign(score=op_bn[v])))
        for v in BN_DELAY_VARIANTS:
            jobs.append(("operational", "binance_delay_1d", v, cost_label, 1, op_bn.assign(score=op_bn[v])))

    comp_rows: list[dict[str, Any]] = []
    port_ret_map: dict[tuple[str, str, str, str], pd.Series] = {}

    with sweep_progress("Oracle Compare", len(jobs), console=active) as progress:
        for univ, sig, var, cost_label, delay_days, job_panel in jobs:
            metrics, port_rets = _evaluate_one_job(
                job_panel,
                cost_label=cost_label,
                delay_days=delay_days,
                btc_rets=btc_rets,
            )
            port_ret_map[(univ, sig, var, cost_label)] = port_rets
            comp_rows.append(
                {
                    "universe": univ,
                    "signal": sig,
                    "variant": var,
                    "cost": cost_label,
                    "delay_days": delay_days,
                    **metrics,
                }
            )
            progress.update(status=f"{univ} {sig}/{var} {cost_label}")
            progress.advance(1, counted=True)

    # Attach execution-date-aligned paired Newey-West t vs binance_delay_1d carry_taker.
    for row in comp_rows:
        univ = row["universe"]
        sig = row["signal"]
        var = row["variant"]
        cost_label = row["cost"]
        ref_key = (univ, "binance_delay_1d", "carry_taker", cost_label)
        if sig == "binance_delay_1d" and var == "carry_taker":
            row["nw_t_vs_bn_d1"] = float("nan")
            row["nw_n_days"] = int(len(port_ret_map[ref_key]))
        else:
            t_val, n_days = aligned_paired_newey_west_t(
                port_ret_map[(univ, sig, var, cost_label)],
                port_ret_map[ref_key],
                lags=21,
            )
            row["nw_t_vs_bn_d1"] = t_val
            row["nw_n_days"] = n_days

    comp_df = pd.DataFrame(comp_rows)

    yearly_rows: list[dict[str, Any]] = []
    for (univ, sig, var, cost_label), port_rets in port_ret_map.items():
        for yr in DEV_YEARS:
            yr_slice = port_rets.loc[port_rets.index.year == yr] if not port_rets.empty else port_rets
            stats = _series_summary_stats(yr_slice)
            beta = compute_realized_btc_beta(yr_slice, btc_rets)
            yearly_rows.append(
                {
                    "universe": univ,
                    "signal": sig,
                    "variant": var,
                    "cost": cost_label,
                    "year": yr,
                    "label": "2025 (Jan-Oct)" if yr == 2025 else str(yr),
                    "btc_beta": beta,
                    **stats,
                }
            )
    yearly_df = pd.DataFrame(yearly_rows)
    gates_df = _build_gates_df(comp_df, yearly_df, universe="matched")

    out_dir.mkdir(parents=True, exist_ok=True)
    comp_df.round(10).to_csv(out_dir / "oracle_comparison.csv", index=False)
    yearly_df.round(10).to_csv(out_dir / "yearly_breakdown.csv", index=False)
    gates_df.round(10).to_csv(out_dir / "gates.csv", index=False)

    _render_report(
        comp_df,
        yearly_df,
        gates_df,
        corr_df,
        smoke=smoke,
        out_dir=out_dir,
        console=active,
    )
    return comp_df, yearly_df, gates_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare OKX, HL, and BN carry oracles on HL execution.")
    parser.add_argument("--smoke", action="store_true", help="Run offline synthetic cross-venue smoke test.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory to write oracle_comparison.csv, yearly_breakdown.csv, and gates.csv.",
    )
    args = parser.parse_args()
    run_comparison(smoke=args.smoke, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
