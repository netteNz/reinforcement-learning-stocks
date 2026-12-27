"""Rich terminal viewer for research experiment leaderboards."""

from __future__ import annotations

import json
import math
import sys
from typing import Any

import pandas as pd
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


def _safe_box(console: Console) -> box.Box:
    enc = (getattr(console.file, "encoding", None) or sys.stdout.encoding or "").lower()
    return box.ROUNDED if "utf" in enc else box.ASCII2


def _trial_label(row: pd.Series) -> str:
    raw = row.get("params_json", "")
    if isinstance(raw, str) and raw.strip():
        try:
            params = json.loads(raw)
        except json.JSONDecodeError:
            params = {}
        if isinstance(params, dict):
            if params.get("name"):
                return str(params["name"])
            parts = []
            if params.get("model"):
                parts.append(str(params["model"]))
            if params.get("variant"):
                parts.append(str(params["variant"]))
            if params.get("horizon_days") is not None:
                parts.append(f"h{params['horizon_days']}d")
            if params.get("l2") is not None:
                parts.append(f"l2={params['l2']}")
            if parts:
                return " ".join(parts)
    return str(row.get("exp_id", "trial"))


def _cfg_label(row: pd.Series) -> str:
    parts = []
    tranche = row.get("tranche_days")
    rebal = row.get("rebalance_step")
    if tranche is not None and pd.notna(tranche) and int(tranche) > 1:
        parts.append(f"T{int(tranche)}")
    elif rebal is not None and pd.notna(rebal) and int(rebal) > 1:
        parts.append(f"R{int(rebal)}")
    vt = row.get("target_vol_ann")
    if vt is not None and pd.notna(vt):
        parts.append(f"VT{int(round(float(vt) * 100))}")
    block = row.get("long_block_col")
    if isinstance(block, str) and block.strip():
        parts.append("DG")
    inv = row.get("inverse_vol_col")
    if isinstance(inv, str) and inv.strip():
        parts.append("IV")
    return " ".join(parts) if parts else "eq"


def _fmt_float(val: Any, fmt: str, default: str = "-") -> str:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return format(f, fmt) if math.isfinite(f) else default


def _styled_value(val: Any, fmt: str, good: float, warn: float, *, higher_is_better: bool = True) -> Text:
    txt = _fmt_float(val, fmt)
    if txt == "-":
        return Text(txt, style="dim")
    f = float(val)
    if higher_is_better:
        style = "bold green" if f >= good else ("yellow" if f >= warn else "red")
    else:
        style = "bold green" if f >= good else ("yellow" if f >= warn else "red")
    return Text(txt, style=style)


def _gate_count(
    row: pd.Series,
    sharpe_gate: float,
    dd_gate: float,
    dsr_gate: float,
) -> tuple[int, Text]:
    sr = float(row.get("net_sharpe", float("nan")))
    dd = float(row.get("max_drawdown", float("nan")))
    dsr = float(row.get("dsr_multi_trial", row.get("dsr_single_trial", float("nan"))))
    passed = int(math.isfinite(sr) and sr > sharpe_gate)
    passed += int(math.isfinite(dd) and dd > dd_gate)
    passed += int(math.isfinite(dsr) and dsr > dsr_gate)
    if passed == 3:
        return passed, Text("3/3 PASS", style="bold green")
    if passed == 2:
        return passed, Text("2/3", style="yellow")
    return passed, Text(f"{passed}/3", style="red")


def render_leaderboard(
    df: pd.DataFrame,
    *,
    title: str | None = None,
    console: Console | None = None,
    sharpe_gate: float = 1.5,
    dd_gate: float = -0.35,
    dsr_gate: float = 0.95,
    top_n: int = 20,
) -> str:
    """Render an experiment leaderboard DataFrame using Rich panels and tables."""
    active_console = console if console is not None else Console(record=True)
    record_mode = console is None or getattr(console, "record", False)
    table_box = _safe_box(active_console)

    if df.empty:
        active_console.print(Panel("No trials found in leaderboard.", title=title or "Research Leaderboard", box=table_box))
        return active_console.export_text() if record_mode else ""

    first = df.iloc[0]
    exp_id = str(first.get("exp_id", "experiment"))
    market = str(first.get("market", "-"))
    interval = str(first.get("interval", "-"))
    holdout_start = str(first.get("holdout_start", "-"))
    unlocked = bool(first.get("holdout_unlocked", False))
    n_trials = int(first.get("n_trials_merged", len(df)))

    vault_style = "bold yellow" if unlocked else "bold cyan"
    vault_label = f"UNLOCKED >= {holdout_start}" if unlocked else f"LOCKED >= {holdout_start}"

    best_idx = 0
    best_gates = -1
    for i in range(len(df)):
        g_cnt, _ = _gate_count(df.iloc[i], sharpe_gate, dd_gate, dsr_gate)
        if g_cnt > best_gates:
            best_gates = g_cnt
            best_idx = i
    best = df.iloc[best_idx]
    _, best_gate_text = _gate_count(best, sharpe_gate, dd_gate, dsr_gate)

    header = Text()
    header.append(f"{exp_id}", style="bold white")
    header.append(f"  |  {market} / {interval}  |  trials: {n_trials}  |  Holdout Vault: ", style="dim")
    header.append(vault_label, style=vault_style)
    header.append("\nTop gate-passing trial: ", style="dim")
    header.append(_trial_label(best), style="bold white")
    header.append(f"  Net SR {_fmt_float(best.get('net_sharpe'), '+.3f')}", style="green" if float(best.get("net_sharpe", 0.0)) > 0 else "red")
    header.append(f"  |  Max DD {_fmt_float(best.get('max_drawdown'), '.1%')}", style="cyan")
    header.append(f"  |  DSR(N) {_fmt_float(best.get('dsr_multi_trial', best.get('dsr_single_trial')), '.4f')}  |  ", style="cyan")
    header.append_text(best_gate_text)

    active_console.print(Panel(header, title=title or f"Experiment Summary: {exp_id}", box=table_box, border_style="blue"))

    wide = active_console.width >= 120
    table = Table(box=table_box, header_style="bold cyan", show_lines=False, pad_edge=False, padding=(0, 1))
    if wide:
        table.add_column("#", justify="right", style="dim", no_wrap=True)
        table.add_column("Trial", style="bold white", no_wrap=True)
        table.add_column("Cfg", style="dim", no_wrap=True)
        table.add_column("Cost", justify="right", style="dim", no_wrap=True)
        table.add_column("Mean IC", justify="right", no_wrap=True)
        table.add_column("IC-IR", justify="right", no_wrap=True)
        table.add_column("Gross SR", justify="right", no_wrap=True)
        table.add_column("Net SR", justify="right", no_wrap=True)
        table.add_column("Turn", justify="right", no_wrap=True)
        table.add_column("Max DD", justify="right", no_wrap=True)
        table.add_column("Cum Ret", justify="right", no_wrap=True)
        table.add_column(f"DSR({n_trials})", justify="right", no_wrap=True)
        table.add_column("Gates", justify="center", no_wrap=True)
    else:
        # Compact 80-col layout with zero truncation of numeric metrics.
        table.add_column("Trial", style="bold white", max_width=19)
        table.add_column("IC", justify="right", no_wrap=True)
        table.add_column("N-SR", justify="right", no_wrap=True)
        table.add_column("DD", justify="right", no_wrap=True)
        table.add_column("Turn", justify="right", no_wrap=True)
        table.add_column("DSR", justify="right", no_wrap=True)
        table.add_column("Gate", justify="center", no_wrap=True)

    for rank, (_, row) in enumerate(df.head(top_n).iterrows(), start=1):
        fee = row.get("fee_bps", 0.0)
        spread = row.get("spread_bps", 0.0)
        cost_str = f"{float(fee):.0f}/{float(spread):.0f}" if pd.notna(fee) and pd.notna(spread) else "-"
        dsr_val = row.get("dsr_multi_trial", row.get("dsr_single_trial", float("nan")))
        g_cnt, gate_txt = _gate_count(row, sharpe_gate, dd_gate, dsr_gate)

        if wide:
            table.add_row(
                str(rank),
                _trial_label(row),
                _cfg_label(row),
                cost_str,
                _styled_value(row.get("mean_ic"), "+.4f", 0.02, 0.0),
                _styled_value(row.get("ic_ir"), "+.3f", 0.12, 0.0),
                _fmt_float(row.get("gross_sharpe"), "+.3f"),
                _styled_value(row.get("net_sharpe"), "+.3f", sharpe_gate, 0.5),
                _fmt_float(row.get("avg_turnover"), ".3f"),
                _styled_value(row.get("max_drawdown"), ".1%", dd_gate, -0.50),
                _styled_value(row.get("cum_return_net"), "+.1%", 0.0, -0.10),
                _styled_value(dsr_val, ".4f", dsr_gate, 0.80),
                gate_txt,
            )
        else:
            short_gate = Text("PASS", style="bold green") if g_cnt == 3 else Text(f"{g_cnt}/3", style="yellow" if g_cnt == 2 else "red")
            table.add_row(
                _trial_label(row),
                _styled_value(row.get("mean_ic"), "+.3f", 0.02, 0.0),
                _styled_value(row.get("net_sharpe"), "+.2f", sharpe_gate, 0.5),
                _styled_value(row.get("max_drawdown"), ".0%", dd_gate, -0.50),
                _fmt_float(row.get("avg_turnover"), ".2f"),
                _styled_value(dsr_val, ".3f", dsr_gate, 0.80),
                short_gate,
            )

    active_console.print(table)
    active_console.print(
        Text(
            f"Cfg codes: T#=tranche days, R#=rebalance step, VT#=vol target %, DG=distress guard, IV=inverse vol  |  Gates: Net SR > {sharpe_gate:.2f}, Max DD > {dd_gate:.0%}, DSR(N) > {dsr_gate:.2f}",
            style="dim",
        )
    )

    if unlocked and "holdout_net_sharpe" in df.columns and df["holdout_net_sharpe"].notna().any():
        ht = Table(box=table_box, header_style="bold yellow", show_lines=False)
        ht.add_column("Trial", style="bold white")
        ht.add_column("Holdout IC", justify="right")
        ht.add_column("Holdout IC-IR", justify="right")
        ht.add_column("Holdout Net SR", justify="right")
        ht.add_column("Periods", justify="right")
        for _, row in df.head(top_n).iterrows():
            if pd.isna(row.get("holdout_net_sharpe")):
                continue
            ht.add_row(
                _trial_label(row),
                _styled_value(row.get("holdout_mean_ic"), "+.4f", 0.02, 0.0),
                _styled_value(row.get("holdout_ic_ir"), "+.3f", 0.12, 0.0),
                _styled_value(row.get("holdout_net_sharpe"), "+.3f", 1.0, 0.0),
                _fmt_float(row.get("holdout_n_periods"), ".0f"),
            )
        active_console.print(Panel(ht, title=f"Holdout Vault Results (>= {holdout_start})", box=table_box, border_style="yellow"))

    return active_console.export_text() if record_mode else ""
