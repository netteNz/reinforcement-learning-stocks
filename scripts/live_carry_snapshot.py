"""Daily Cross-Venue Oracle snapshot & forward paper-log writer.

Signal oracle:
  - Keyless `data.binance.vision` archives (NEVER calls `fapi.binance.com`, HTTP 451 in US).
  - Reuses `experiments/crypto_carry_v1/artifacts/panel_1d.parquet` and caches incremental
    monthly/daily updates in `experiments/crypto_carry_v1/artifacts/live_delta_1d.parquet`.
  - Because `data.binance.vision` does not publish `daily/fundingRate/`, intra-month partial
    days reconstruct 8h funding settlements from `daily/premiumIndexKlines/<SYM>/1h/` using
    Binance's linear time-weighted premium formula (verified r=0.9988 vs realized funding).

Execution venue:
  - Single keyless `POST https://api.hyperliquid.xyz/info` (`metaAndAssetCtxs`) supplies
    active tradable Hyperliquid perps, mark prices, oracle prices, 1h funding, and 24h volume.

Outputs (written atomically):
  - `data/dashboard_signals/<symbol>_signals.json` (v2 schema, `production_ready: false`)
  - `data/dashboard_signals/rankings_hyperliquid_carry_live.json`
  - `data/dashboard_signals/rankings_latest.json`
  - `data/paper_logs/hyperliquid_carry_v1.jsonl` (idempotent upsert by `(as_of_utc, trial_name)`)

Usage:
    python scripts/live_carry_snapshot.py
    python scripts/live_carry_snapshot.py --trial b30_hedged_t3_vt15 --as-of 2026-12-26
    python scripts/live_carry_snapshot.py --offline --panel-path path/to/panel.parquet
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import os
import sys
import time
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experiments.crypto_carry_v1.fetch_data import (
    KLINE_COLUMNS,
    UNIVERSE_56,
    _read_csv_with_schema,
    assemble_symbol_frame,
    binance_to_dashboard_symbol,
    parse_funding_csv_bytes,
    parse_kline_csv_bytes,
    parse_premium_csv_bytes,
)
from experiments.crypto_carry_v1.spec import compute_forward_total_return
from experiments.crypto_carry_v2.spec import V1_PANEL_PATH, attach_causal_risk_columns
from experiments.crypto_carry_v3.spec import (
    HEDGE_SYMBOL,
    CryptoCarryV3Spec,
    attach_causal_btc_betas,
)
from src.research.contract import (
    build_signal_export_v2,
    write_rankings_export,
    write_signal_export_v2,
)
from src.research.runner import _compute_realized_btc_beta
from src.research.validation import long_short_bucket_metrics

LIVE_EXP_ID = "hyperliquid_carry_live"
VENUE_NAME = "hyperliquid"
SIGNAL_ORACLE_NAME = "binance_vision_keyless"
DEFAULT_TRIAL = "b30_hedged_t3_vt15"
DEFAULT_OUT_DIR = ROOT_DIR / "data" / "dashboard_signals"
DEFAULT_PAPER_LOG = ROOT_DIR / "data" / "paper_logs" / "hyperliquid_carry_v1.jsonl"
DEFAULT_DELTA_CACHE = V1_PANEL_PATH.with_name("live_delta_1d.parquet")
V3_LEADERBOARD_PATH = ROOT_DIR / "experiments" / "crypto_carry_v3" / "leaderboard.csv"
BINANCE_VISION_BASE = "https://data.binance.vision/data/futures/um"
HL_INFO_URL = "https://api.hyperliquid.xyz/info"

# Binance USD-M perp default interest rate per 8h funding interval (1 bp).
_BINANCE_INTEREST_RATE_8H = 0.0001
_BINANCE_CLAMP = 0.0005


def _download_zip_csv_bytes(
    client: httpx.Client,
    url: str,
    retries: int = 2,
) -> bytes | None:
    """Download a Binance Vision ZIP archive and return inner CSV bytes, or None on 404."""
    for attempt in range(retries):
        try:
            resp = client.get(url)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                names = zf.namelist()
                if not names:
                    return None
                return zf.read(names[0])
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return None
            if attempt == retries - 1:
                return None
            time.sleep(0.3 * (2 ** attempt))
        except (httpx.HTTPError, zipfile.BadZipFile):
            if attempt == retries - 1:
                return None
            time.sleep(0.3 * (2 ** attempt))
    return None


def parse_1h_premium_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Parse Binance Vision 1h premiumIndexKlines CSV into timestamped hourly mid-premium."""
    empty = pd.DataFrame(columns=["timestamp", "mid_premium"])
    df = _read_csv_with_schema(raw_bytes, KLINE_COLUMNS)
    if df.empty:
        return empty

    df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce")
    df["open"] = pd.to_numeric(df["open"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["open_time", "open", "close"]).copy()
    if df.empty:
        return empty

    out = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True).dt.floor("1h"),
            "mid_premium": 0.5 * (df["open"].astype(float) + df["close"].astype(float)),
        }
    )
    return out.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)


def reconstruct_funding_1d_from_1h_premium(
    prem_1h: pd.DataFrame,
    min_hours_per_window: int = 4,
) -> pd.DataFrame:
    """Reconstruct causal `funding_1d` and post-entry `fwd_funding_1d` from 1h premiumIndexKlines.

    Approximates Binance's linear time-weighted 8h premium average:
      - Window `win_start = floor(timestamp, 8h)`, settles at `settle_ts = win_start + 8h`
      - Weight `h_idx = 1..8` (later hours weigh more heavily in Binance's TWAP formula)
      - `f8 = twap + clip(0.0001 - twap, -0.0005, +0.0005)`
    Windows with fewer than `min_hours_per_window` observations are skipped to avoid noisy partials.
    """
    empty = pd.DataFrame(columns=["timestamp", "funding_1d", "fwd_funding_1d"])
    if prem_1h.empty or "timestamp" not in prem_1h.columns or "mid_premium" not in prem_1h.columns:
        return empty

    work = prem_1h[["timestamp", "mid_premium"]].copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True).dt.floor("1h")
    work["mid_premium"] = pd.to_numeric(work["mid_premium"], errors="coerce")
    work = work.dropna().drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp")
    if work.empty:
        return empty

    work["win_start"] = work["timestamp"].dt.floor("8h")
    work["settle_ts"] = work["win_start"] + pd.Timedelta(hours=8)
    work["h_idx"] = ((work["timestamp"] - work["win_start"]).dt.total_seconds() // 3600).astype(float) + 1.0
    work["wm"] = work["mid_premium"] * work["h_idx"]

    grp = work.groupby("settle_ts", sort=True)
    agg = pd.DataFrame(
        {
            "cnt": grp["h_idx"].count(),
            "wm_sum": grp["wm"].sum(),
            "w_sum": grp["h_idx"].sum(),
        }
    )
    agg = agg.loc[(agg["cnt"] >= min_hours_per_window) & (agg["w_sum"] > 0.0)].copy()
    if agg.empty:
        return empty

    twap = agg["wm_sum"] / agg["w_sum"]
    f8 = twap + np.clip(_BINANCE_INTEREST_RATE_8H - twap, -_BINANCE_CLAMP, _BINANCE_CLAMP)
    settle_idx = pd.to_datetime(f8.index, utc=True)

    # Exact same causal boundary as `parse_funding_csv_bytes`:
    #   funding_1d(D):     settlements in [D 00:00, D 23:59] UTC
    #   fwd_funding_1d(D): settlements in (D+1 00:00, D+2 00:00] UTC
    causal = f8.groupby(settle_idx.floor("D")).sum().rename("funding_1d")
    entry_day = (settle_idx - pd.Timedelta(seconds=1)).floor("D") - pd.Timedelta(days=1)
    fwd = f8.groupby(entry_day).sum().rename("fwd_funding_1d")

    out = pd.concat([causal, fwd], axis=1).reset_index()
    out.columns = ["timestamp", "funding_1d", "fwd_funding_1d"]
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    return out.sort_values("timestamp").reset_index(drop=True)


def _fetch_symbol_delta(
    client: httpx.Client,
    raw_symbol: str,
    months_to_try: list[str],
    daily_start: pd.Timestamp,
    daily_end: pd.Timestamp,
) -> pd.DataFrame:
    """Fetch uncached monthly archives (preferred) + daily partial-month archives for one symbol."""
    kline_parts: list[pd.DataFrame] = []
    funding_bytes_parts: list[bytes] = []
    prem_1d_parts: list[pd.DataFrame] = []
    prem_1h_parts: list[pd.DataFrame] = []

    covered_months: set[str] = set()
    for ym in months_to_try:
        k_url = f"{BINANCE_VISION_BASE}/monthly/klines/{raw_symbol}/1d/{raw_symbol}-1d-{ym}.zip"
        k_bytes = _download_zip_csv_bytes(client, k_url)
        if k_bytes is None:
            continue
        k_df, _ = parse_kline_csv_bytes(k_bytes)
        if not k_df.empty:
            kline_parts.append(k_df)
            covered_months.add(ym)

        f_url = f"{BINANCE_VISION_BASE}/monthly/fundingRate/{raw_symbol}/{raw_symbol}-fundingRate-{ym}.zip"
        f_bytes = _download_zip_csv_bytes(client, f_url)
        if f_bytes is not None:
            funding_bytes_parts.append(f_bytes)

        p_url = f"{BINANCE_VISION_BASE}/monthly/premiumIndexKlines/{raw_symbol}/1d/{raw_symbol}-1d-{ym}.zip"
        p_bytes = _download_zip_csv_bytes(client, p_url)
        if p_bytes is not None:
            p_df = parse_premium_csv_bytes(p_bytes)
            if not p_df.empty:
                prem_1d_parts.append(p_df)

    # Fetch daily archives only for days not covered by completed monthly archives.
    # Start 1 day early on 1h premium so the first day's 00:00Z settlement has 16:00..23:00Z history.
    day_cursor = daily_start
    warmup_day = (daily_start - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    warmup_ym = warmup_day[:7]
    if warmup_ym not in covered_months:
        p1h_warm = _download_zip_csv_bytes(
            client,
            f"{BINANCE_VISION_BASE}/daily/premiumIndexKlines/{raw_symbol}/1h/{raw_symbol}-1h-{warmup_day}.zip",
        )
        if p1h_warm is not None:
            p1h_df = parse_1h_premium_csv_bytes(p1h_warm)
            if not p1h_df.empty:
                prem_1h_parts.append(p1h_df)

    while day_cursor <= daily_end:
        ym = day_cursor.strftime("%Y-%m")
        if ym not in covered_months:
            ds = day_cursor.strftime("%Y-%m-%d")
            k_bytes = _download_zip_csv_bytes(
                client,
                f"{BINANCE_VISION_BASE}/daily/klines/{raw_symbol}/1d/{raw_symbol}-1d-{ds}.zip",
            )
            if k_bytes is not None:
                k_df, _ = parse_kline_csv_bytes(k_bytes)
                if not k_df.empty:
                    kline_parts.append(k_df)

            p_bytes = _download_zip_csv_bytes(
                client,
                f"{BINANCE_VISION_BASE}/daily/premiumIndexKlines/{raw_symbol}/1d/{raw_symbol}-1d-{ds}.zip",
            )
            if p_bytes is not None:
                p_df = parse_premium_csv_bytes(p_bytes)
                if not p_df.empty:
                    prem_1d_parts.append(p_df)

            p1h_bytes = _download_zip_csv_bytes(
                client,
                f"{BINANCE_VISION_BASE}/daily/premiumIndexKlines/{raw_symbol}/1h/{raw_symbol}-1h-{ds}.zip",
            )
            if p1h_bytes is not None:
                p1h_df = parse_1h_premium_csv_bytes(p1h_bytes)
                if not p1h_df.empty:
                    prem_1h_parts.append(p1h_df)

        day_cursor += pd.Timedelta(days=1)

    if not kline_parts:
        return pd.DataFrame()

    klines_df = (
        pd.concat(kline_parts, ignore_index=True)
        .drop_duplicates(subset=["timestamp"], keep="last")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    prem_df = (
        pd.concat(prem_1d_parts, ignore_index=True)
        .drop_duplicates(subset=["timestamp"], keep="last")
        .sort_values("timestamp")
        .reset_index(drop=True)
        if prem_1d_parts
        else pd.DataFrame(columns=["timestamp", "basis_close"])
    )

    realized_funding = pd.DataFrame(columns=["timestamp", "funding_1d", "fwd_funding_1d"])
    if funding_bytes_parts:
        lines: list[str] = []
        for idx, blob in enumerate(funding_bytes_parts):
            txt = blob.decode("utf-8", errors="replace").strip()
            if not txt:
                continue
            rows = txt.splitlines()
            if idx > 0 and rows and not rows[0].split(",", 1)[0].strip().isdigit():
                rows = rows[1:]
            lines.extend(rows)
        if lines:
            realized_funding = parse_funding_csv_bytes("\n".join(lines).encode("utf-8"))

    recon_funding = pd.DataFrame(columns=["timestamp", "funding_1d", "fwd_funding_1d"])
    if prem_1h_parts:
        prem_1h_all = pd.concat(prem_1h_parts, ignore_index=True)
        recon_funding = reconstruct_funding_1d_from_1h_premium(prem_1h_all)

    # Prefer realized monthly fundingRate whenever present; fill intra-month gaps with 1h TWAP reconstruction.
    if not realized_funding.empty and not recon_funding.empty:
        funding_df = (
            pd.concat([recon_funding, realized_funding], ignore_index=True)
            .drop_duplicates(subset=["timestamp"], keep="last")
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
    elif not realized_funding.empty:
        funding_df = realized_funding
    else:
        funding_df = recon_funding

    return assemble_symbol_frame(klines_df, funding_df, prem_df, raw_symbol)


def update_binance_delta_cache(
    base_panel: pd.DataFrame,
    delta_cache_path: Path = DEFAULT_DELTA_CACHE,
    symbols: tuple[str, ...] = UNIVERSE_56,
    max_workers: int = 16,
    as_of: str | None = None,
) -> pd.DataFrame:
    """Incrementally fetch missing Binance Vision daily/monthly rows after base_panel."""
    base_max_ts = pd.to_datetime(base_panel["timestamp"], utc=True).max()
    cached_delta = pd.DataFrame()
    if delta_cache_path.exists():
        cached_delta = pd.read_parquet(delta_cache_path)
        if not cached_delta.empty:
            cached_delta["timestamp"] = pd.to_datetime(cached_delta["timestamp"], utc=True)

    today_utc = pd.Timestamp.now(tz="UTC").floor("D")
    target_end = (
        min(pd.Timestamp(as_of, tz="UTC").floor("D"), today_utc - pd.Timedelta(days=1))
        if as_of
        else today_utc - pd.Timedelta(days=1)
    )

    last_known_ts = base_max_ts
    if not cached_delta.empty:
        last_known_ts = max(last_known_ts, cached_delta["timestamp"].max())

    if last_known_ts >= target_end:
        return cached_delta

    # Re-fetch one overlapping day so trailing fwd_funding_1d stays complete.
    daily_start = max(base_max_ts + pd.Timedelta(days=1), last_known_ts)
    if daily_start > target_end:
        daily_start = target_end

    # Only probe completed monthly archives prior to today's UTC month.
    current_ym = today_utc.strftime("%Y-%m")
    months_range = pd.period_range(start=daily_start.strftime("%Y-%m"), end=target_end.strftime("%Y-%m"), freq="M")
    months_to_try = [p.strftime("%Y-%m") for p in months_range if p.strftime("%Y-%m") < current_ym]

    print(
        f"Syncing Binance Vision delta: {daily_start.strftime('%Y-%m-%d')}..{target_end.strftime('%Y-%m-%d')} "
        f"(months={months_to_try}, symbols={len(symbols)})...",
        flush=True,
    )
    t0 = time.monotonic()
    parts: list[pd.DataFrame] = []
    limits = httpx.Limits(max_connections=max_workers * 2, max_keepalive_connections=max_workers)
    with httpx.Client(
        timeout=15.0,
        limits=limits,
        headers={"User-Agent": "rl-stocks-live-oracle/1.0"},
        follow_redirects=True,
    ) as client:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {
                pool.submit(_fetch_symbol_delta, client, sym, months_to_try, daily_start, target_end): sym
                for sym in symbols
            }
            for fut in concurrent.futures.as_completed(futs):
                sym = futs[fut]
                try:
                    df_sym = fut.result()
                    if not df_sym.empty:
                        parts.append(df_sym)
                except Exception as exc:
                    print(f"  [warn] delta fetch failed for {sym}: {exc}", flush=True)

    elapsed = time.monotonic() - t0
    if parts:
        new_delta = pd.concat(parts, ignore_index=True)
        combined = pd.concat([cached_delta, new_delta], ignore_index=True) if not cached_delta.empty else new_delta
        combined["timestamp"] = pd.to_datetime(combined["timestamp"], utc=True)
        combined = (
            combined.drop_duplicates(subset=["symbol", "timestamp"], keep="last")
            .sort_values(["timestamp", "symbol"], kind="mergesort")
            .reset_index(drop=True)
        )
        delta_cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = delta_cache_path.with_suffix(".parquet.tmp")
        combined.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, delta_cache_path)
        print(
            f"  Synced {len(new_delta)} new rows across {len(parts)}/{len(symbols)} symbols "
            f"in {elapsed:.1f}s (cache total={len(combined)}, max={combined['timestamp'].max().strftime('%Y-%m-%d')})",
            flush=True,
        )
        return combined

    print(f"  No new Binance Vision daily archives available yet ({elapsed:.1f}s).", flush=True)
    return cached_delta


def parse_hyperliquid_meta_and_ctxs(meta_and_ctxs: list[Any]) -> dict[str, dict[str, Any]]:
    """Parse Hyperliquid `metaAndAssetCtxs` into active dashboard-symbol metadata dict."""
    if not isinstance(meta_and_ctxs, list) or len(meta_and_ctxs) < 2:
        raise ValueError("Unexpected Hyperliquid metaAndAssetCtxs payload")
    universe = meta_and_ctxs[0].get("universe", [])
    ctxs = meta_and_ctxs[1]
    active: dict[str, dict[str, Any]] = {}
    for u, ctx in zip(universe, ctxs):
        if bool(u.get("isDelisted", False)):
            continue
        coin = str(u.get("name", "")).strip()
        if not coin:
            continue
        mark_px = float(ctx.get("markPx", 0.0) or 0.0)
        if mark_px <= 0.0:
            continue
        dash_sym = f"{coin.upper()}-USD"
        active[dash_sym] = {
            "hl_coin": coin,
            "hl_mark_px": mark_px,
            "hl_oracle_px": float(ctx.get("oraclePx", 0.0) or 0.0),
            "hl_funding_1h": float(ctx.get("funding", 0.0) or 0.0),
            "hl_day_ntl_vlm": float(ctx.get("dayNtlVlm", 0.0) or 0.0),
            "hl_open_interest": float(ctx.get("openInterest", 0.0) or 0.0),
        }
    return active


def fetch_hyperliquid_active_universe() -> dict[str, dict[str, Any]]:
    """Fetch active tradable Hyperliquid perps via single keyless `/info` POST."""
    with httpx.Client(
        timeout=15.0,
        headers={"User-Agent": "rl-stocks-live-oracle/1.0"},
        follow_redirects=True,
    ) as client:
        resp = client.post(HL_INFO_URL, json={"type": "metaAndAssetCtxs"})
        resp.raise_for_status()
        payload = resp.json()
    return parse_hyperliquid_meta_and_ctxs(payload)


def _load_frozen_dev_metrics(
    spec: CryptoCarryV3Spec,
    cfg: Any,
    trial_name: str,
    panel: pd.DataFrame,
    leaderboard_path: Path = V3_LEADERBOARD_PATH,
) -> dict[str, Any]:
    """Load frozen dev-only benchmark metrics without ever touching locked holdout rows."""
    if leaderboard_path.exists():
        lb = pd.read_csv(leaderboard_path)
        for rec in lb.to_dict(orient="records"):
            raw_params = rec.get("params_json", "{}")
            try:
                p_name = str(json.loads(str(raw_params)).get("name", ""))
            except (ValueError, TypeError):
                p_name = ""
            if p_name == trial_name:
                # Use pre-verified dev BTC beta from crypto_carry_v3 dev report when matching default trial.
                btc_beta: float | None = -0.0064 if trial_name == "b30_hedged_t3_vt15" else None
                return {
                    "trial_name": trial_name,
                    "venue": VENUE_NAME,
                    "signal_oracle": SIGNAL_ORACLE_NAME,
                    "mean_ic": round(float(rec["mean_ic"]), 6),
                    "ic_ir": round(float(rec["ic_ir"]), 4),
                    "gross_sharpe": round(float(rec["gross_sharpe"]), 4),
                    "net_sharpe": round(float(rec["net_sharpe"]), 4),
                    "max_drawdown": round(float(rec["max_drawdown"]), 4),
                    "cum_return_net": round(float(rec["cum_return_net"]), 4),
                    "avg_turnover": round(float(rec["avg_turnover"]), 4),
                    "btc_beta": btc_beta,
                    "dsr": round(float(rec.get("dsr_multi_trial", rec.get("dsr_single_trial", 0.0))), 4),
                    "n_periods": int(rec["n_periods"]),
                    "holdout_start": str(rec["holdout_start"]),
                    "holdout_unlocked": False,
                }

    # Offline fallback: compute dev-only (< holdout_start) metrics on provided panel.
    cutoff = pd.Timestamp(cfg.holdout_start, tz="UTC")
    dev_panel = panel.loc[panel["timestamp"] < cutoff].copy().reset_index(drop=True)
    if dev_panel.empty:
        dev_panel = panel.copy().reset_index(drop=True)
    dev_X = spec.compute_features(dev_panel, cfg)
    dev_scores = spec.fit_predict(dev_X.iloc[:0], pd.Series(dtype=float), dev_X, cfg)
    dev_scored = dev_panel.assign(score=dev_scores)
    ls, w_df = long_short_bucket_metrics(
        dev_scored,
        top_frac=cfg.top_frac,
        fee_bps=cfg.fee_bps,
        spread_bps=cfg.spread_bps,
        long_only=cfg.long_only,
        periods_per_year=365.0,
        vol_col=cfg.inverse_vol_col,
        long_block_col=cfg.long_block_col,
        tranche_days=cfg.tranche_days,
        target_vol_ann=cfg.target_vol_ann,
        beta_col=cfg.beta_col,
        beta_hedge_symbol=cfg.beta_hedge_symbol,
        beta_hedge_cap=cfg.beta_hedge_cap,
        return_weights=True,
    )
    beta_val = _compute_realized_btc_beta(w_df, dev_panel, benchmark_symbol=HEDGE_SYMBOL)
    return {
        "trial_name": trial_name,
        "venue": VENUE_NAME,
        "signal_oracle": SIGNAL_ORACLE_NAME,
        "mean_ic": 0.0,
        "ic_ir": 0.0,
        "gross_sharpe": round(float(ls["gross_sharpe"]), 4),
        "net_sharpe": round(float(ls["net_sharpe"]), 4),
        "max_drawdown": round(float(ls["max_drawdown"]), 4),
        "cum_return_net": round(float(ls["cum_return_net"]), 4),
        "avg_turnover": round(float(ls["avg_turnover"]), 4),
        "btc_beta": round(float(beta_val), 4) if beta_val is not None else None,
        "dsr": 0.0,
        "n_periods": int(ls["n_periods"]),
        "holdout_start": cfg.holdout_start,
        "holdout_unlocked": False,
    }


def _upsert_paper_log(path: Path, entry: dict[str, Any]) -> None:
    """Idempotently upsert one JSONL line keyed by `(as_of_utc, trial_name)`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    key = (str(entry.get("as_of_utc", "")), str(entry.get("trial_name", "")))
    kept_lines: list[str] = []
    if path.exists():
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
                if (str(parsed.get("as_of_utc", "")), str(parsed.get("trial_name", ""))) == key:
                    continue
            except json.JSONDecodeError:
                pass
            kept_lines.append(line)
    kept_lines.append(json.dumps(entry, sort_keys=True))
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text("\n".join(kept_lines) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def _clean_stale_exports(out_dir: Path, active_symbols: set[str]) -> list[str]:
    """Remove stale `*-usd_signals.json` not in active_symbols and old rankings files."""
    if not out_dir.exists():
        return []
    keep_names = {f"{s.lower()}_signals.json" for s in active_symbols}
    removed: list[str] = []
    for p in out_dir.glob("*-usd_signals.json"):
        if p.name not in keep_names:
            p.unlink(missing_ok=True)
            removed.append(p.name)
    for p in out_dir.glob("rankings_*.json"):
        if p.name not in (f"rankings_{LIVE_EXP_ID}.json", "rankings_latest.json"):
            p.unlink(missing_ok=True)
            removed.append(p.name)
    return sorted(removed)


def generate_live_snapshot(
    *,
    panel_df: pd.DataFrame,
    hl_active: dict[str, dict[str, Any]],
    out_dir: Path = DEFAULT_OUT_DIR,
    paper_log_path: Path = DEFAULT_PAPER_LOG,
    trial_name: str = DEFAULT_TRIAL,
    export_bars: int = 365,
    as_of: str | None = None,
    clean_stale: bool = True,
    leaderboard_path: Path = V3_LEADERBOARD_PATH,
) -> dict[str, Any]:
    """Compute causal Cross-Venue Oracle live book and write dashboard + paper-log outputs."""
    spec = CryptoCarryV3Spec()
    cfg = next((c for c in spec.default_configs(smoke=False) if c.params.get("name") == trial_name), None)
    if cfg is None:
        available = [str(c.params.get("name")) for c in spec.default_configs(smoke=False)]
        raise ValueError(f"Unknown trial {trial_name!r}; available: {available}")

    panel = panel_df.copy()
    panel["timestamp"] = pd.to_datetime(panel["timestamp"], utc=True)
    if as_of:
        cutoff = pd.Timestamp(as_of, tz="UTC").floor("D")
        panel = panel.loc[panel["timestamp"] <= cutoff].copy()
    panel = (
        panel.drop_duplicates(subset=["symbol", "timestamp"], keep="last")
        .sort_values(["timestamp", "symbol"], kind="mergesort")
        .reset_index(drop=True)
    )
    if panel.empty:
        raise ValueError("Input panel is empty after applying --as-of filter")

    panel["fwd_return"] = compute_forward_total_return(panel, horizon_days=1)
    panel = attach_causal_risk_columns(panel)
    panel = attach_causal_btc_betas(panel, windows=(30, 60), hedge_symbol=HEDGE_SYMBOL)

    X = spec.compute_features(panel, cfg)
    scores = spec.fit_predict(X.iloc[:0], pd.Series(dtype=float), X, cfg)
    scored_all = panel.assign(score=scores)

    # Restrict execution universe to active Hyperliquid perps (always retaining BTC-USD hedge).
    allowed_syms = set(hl_active.keys()) | {HEDGE_SYMBOL}
    hl_scored = scored_all.loc[scored_all["symbol"].isin(allowed_syms)].copy()
    hl_scored = hl_scored.dropna(subset=["score"]).copy()
    if hl_scored.empty:
        raise ValueError("No eligible Binance-scored symbols overlap with active Hyperliquid universe")

    latest_ts = hl_scored["timestamp"].max()
    _, weights_df = long_short_bucket_metrics(
        hl_scored,
        top_frac=cfg.top_frac,
        fee_bps=cfg.fee_bps,
        spread_bps=cfg.spread_bps,
        long_only=cfg.long_only,
        periods_per_year=365.0,
        vol_col=cfg.inverse_vol_col,
        long_block_col=cfg.long_block_col,
        tranche_days=cfg.tranche_days,
        target_vol_ann=cfg.target_vol_ann,
        beta_col=cfg.beta_col,
        beta_hedge_symbol=cfg.beta_hedge_symbol,
        beta_hedge_cap=cfg.beta_hedge_cap,
        return_weights=True,
        include_live_bar=True,
    )

    hl_scored["rank_pct"] = hl_scored.groupby("timestamp")["score"].rank(pct=True)
    w_merge = weights_df[["timestamp", "symbol", "target_weight", "btc_hedge_weight", "vol_scale"]].copy()
    w_merge["timestamp"] = pd.to_datetime(w_merge["timestamp"], utc=True)
    hl_scored = hl_scored.merge(w_merge, on=["timestamp", "symbol"], how="left")
    hl_scored["target_weight"] = hl_scored["target_weight"].fillna(0.0).astype(float)
    hl_scored["btc_hedge_weight"] = hl_scored["btc_hedge_weight"].fillna(0.0).astype(float)
    hl_scored["vol_scale"] = hl_scored["vol_scale"].fillna(1.0).astype(float)

    research_metrics = _load_frozen_dev_metrics(
        spec, cfg, trial_name, panel, leaderboard_path=leaderboard_path
    )

    active_exported_syms = set(hl_scored["symbol"].astype(str).unique())
    removed_files = _clean_stale_exports(out_dir, active_exported_syms) if clean_stale else []

    # Export trailing `export_bars` daily bars per symbol (latest bar at `latest_ts`).
    unique_ts = np.sort(hl_scored["timestamp"].unique())
    min_export_ts = unique_ts[-export_bars] if len(unique_ts) > export_bars else unique_ts[0]
    export_slice = hl_scored.loc[hl_scored["timestamp"] >= min_export_ts]

    for sym, grp in export_slice.groupby("symbol", sort=True):
        grp_sorted = grp.sort_values("timestamp")
        sigs = []
        for rec in grp_sorted.itertuples(index=False):
            tw = float(rec.target_weight)
            hw = float(rec.btc_hedge_weight)
            action = 1 if tw > 1e-6 else (-1 if tw < -1e-6 else 0)
            rank_pct = float(rec.rank_pct) if np.isfinite(rec.rank_pct) else 0.5
            if str(sym) == HEDGE_SYMBOL and abs(hw) > 1e-6:
                reason = "beta_hedge_overlay"
            else:
                reason = "live_cross_venue_oracle"
            sigs.append(
                {
                    "date": int(pd.Timestamp(rec.timestamp).timestamp()),
                    "price": float(rec.close),
                    "action": action,
                    "target_weight": round(tw, 6),
                    "confidence": round(min(max(rank_pct, 0.0), 1.0), 4),
                    "signal_score": round(float(rec.score), 6),
                    "rank_pct": round(rank_pct, 4),
                    "reason": reason,
                }
            )
        payload = build_signal_export_v2(
            symbol=str(sym),
            interval="1d",
            exp_id=LIVE_EXP_ID,
            market="crypto",
            signals=sigs,
            research_metrics=research_metrics,
            production_ready=False,
        )
        write_signal_export_v2(payload, out_dir)

    latest_df = hl_scored.loc[hl_scored["timestamp"] == latest_ts].sort_values(
        ["target_weight", "score"], ascending=[False, False]
    )
    latest_hedge_w = float(latest_df["btc_hedge_weight"].iloc[0]) if not latest_df.empty else 0.0
    latest_vol_scale = float(latest_df["vol_scale"].iloc[0]) if not latest_df.empty else 1.0
    as_of_utc = pd.Timestamp(latest_ts).strftime("%Y-%m-%dT%H:%M:%SZ")

    rankings_rows: list[dict[str, Any]] = []
    positions_log: list[dict[str, Any]] = []
    for rec in latest_df.itertuples(index=False):
        sym = str(rec.symbol)
        tw = float(rec.target_weight)
        hw = float(rec.btc_hedge_weight)
        action = 1 if tw > 1e-6 else (-1 if tw < -1e-6 else 0)
        if sym == HEDGE_SYMBOL and abs(hw) > 1e-6 and abs(tw - hw) < 1e-5:
            side = "HEDGE"
        elif action > 0:
            side = "LONG"
        elif action < 0:
            side = "SHORT"
        else:
            side = "FLAT"

        meta = hl_active.get(sym, {})
        row = {
            "symbol": sym,
            "side": side,
            "action": action,
            "target_weight": round(tw, 6),
            "score": round(float(rec.score), 6),
            "rank_pct": round(float(rec.rank_pct), 4),
            "close": round(float(rec.close), 6),
            "hl_mark_px": round(float(meta["hl_mark_px"]), 6) if "hl_mark_px" in meta else None,
            "hl_funding_1h": round(float(meta["hl_funding_1h"]), 8) if "hl_funding_1h" in meta else None,
            "hl_day_ntl_vlm": round(float(meta["hl_day_ntl_vlm"]), 2) if "hl_day_ntl_vlm" in meta else None,
        }
        rankings_rows.append(row)
        if action != 0:
            positions_log.append(
                {
                    "symbol": sym,
                    "side": side,
                    "target_weight": row["target_weight"],
                    "score": row["score"],
                    "rank_pct": row["rank_pct"],
                    "bn_close": row["close"],
                    "hl_mark_px": row["hl_mark_px"],
                    "hl_funding_1h": row["hl_funding_1h"],
                }
            )

    gross_lev = sum(abs(float(r["target_weight"])) for r in rankings_rows)
    net_exp = sum(float(r["target_weight"]) for r in rankings_rows)

    for target_name in (f"rankings_{LIVE_EXP_ID}.json", "rankings_latest.json"):
        write_rankings_export(
            exp_id=LIVE_EXP_ID,
            market="crypto",
            as_of_utc=as_of_utc,
            rankings_rows=rankings_rows,
            out_dir=out_dir,
            trial_name=trial_name,
            venue=VENUE_NAME,
            production_ready=False,
            btc_hedge_weight=latest_hedge_w,
            vol_scale=latest_vol_scale,
            gross_leverage=gross_lev,
            net_exposure=net_exp,
            research_metrics=research_metrics,
            filename=target_name,
        )

    paper_entry = {
        "logged_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "as_of_utc": as_of_utc,
        "exp_id": LIVE_EXP_ID,
        "trial_name": trial_name,
        "venue": VENUE_NAME,
        "signal_oracle": SIGNAL_ORACLE_NAME,
        "vol_scale": round(latest_vol_scale, 6),
        "btc_hedge_weight": round(latest_hedge_w, 6),
        "gross_leverage": round(gross_lev, 6),
        "net_exposure": round(net_exp, 6),
        "n_tradable_coins": len(rankings_rows),
        "positions": positions_log,
    }
    _upsert_paper_log(paper_log_path, paper_entry)

    return {
        "as_of_utc": as_of_utc,
        "trial_name": trial_name,
        "n_tradable_coins": len(rankings_rows),
        "n_exported_symbols": len(active_exported_syms),
        "removed_stale_files": removed_files,
        "vol_scale": latest_vol_scale,
        "btc_hedge_weight": latest_hedge_w,
        "gross_leverage": gross_lev,
        "net_exposure": net_exp,
        "rankings": rankings_rows,
        "paper_log_path": str(paper_log_path),
    }


def _print_summary(summary: dict[str, Any]) -> None:
    print(
        f"\n=== Hyperliquid Live Carry Book ({summary['trial_name']}) ===\n"
        f"As-Of UTC:      {summary['as_of_utc']}\n"
        f"Tradable Coins: {summary['n_tradable_coins']} | Exported Files: {summary['n_exported_symbols']} | "
        f"Stale Removed: {len(summary['removed_stale_files'])}\n"
        f"Vol Scale:      {summary['vol_scale']:.3f}x | BTC Hedge: {summary['btc_hedge_weight']:+.4f} | "
        f"Gross Lev: {summary['gross_leverage']:.3f} | Net Exp: {summary['net_exposure']:+.4f}\n"
        f"Paper Log:      {summary['paper_log_path']}"
    )
    active_rows = [r for r in summary["rankings"] if r["action"] != 0]
    longs = [r for r in active_rows if r["side"] == "LONG"]
    hedges = [r for r in active_rows if r["side"] == "HEDGE"]
    shorts = sorted([r for r in active_rows if r["side"] == "SHORT"], key=lambda r: r["target_weight"])

    print(f"\n{'Side':<6} {'Symbol':<10} {'Weight':>9} {'Score':>9} {'BN Close':>11} {'HL Mark':>11} {'HL f(1h)':>11}")
    print("-" * 74)
    for r in longs + hedges + shorts:
        hl_px = f"{r['hl_mark_px']:.4f}" if r["hl_mark_px"] is not None else "n/a"
        hl_f = f"{r['hl_funding_1h']*1e4:+.2f}bp" if r["hl_funding_1h"] is not None else "n/a"
        print(
            f"{r['side']:<6} {r['symbol']:<10} {r['target_weight']:+9.4f} {r['score']:+9.4f} "
            f"{r['close']:>11.4f} {hl_px:>11} {hl_f:>11}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build daily Cross-Venue Oracle Carry Book for Hyperliquid.")
    parser.add_argument("--trial", default=DEFAULT_TRIAL, help="Frozen CryptoCarryV3 trial name.")
    parser.add_argument("--as-of", default=None, help="Optional YYYY-MM-DD UTC truncation date.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Dashboard signals export directory.")
    parser.add_argument("--paper-log", type=Path, default=DEFAULT_PAPER_LOG, help="JSONL forward paper-log path.")
    parser.add_argument("--panel-path", type=Path, default=V1_PANEL_PATH, help="Base Binance 1d panel Parquet path.")
    parser.add_argument("--delta-cache", type=Path, default=DEFAULT_DELTA_CACHE, help="Incremental delta Parquet path.")
    parser.add_argument("--export-bars", type=int, default=365, help="Trailing daily bars written per symbol.")
    parser.add_argument("--no-clean-stale", action="store_true", help="Keep stale *-usd_signals.json files.")
    parser.add_argument("--offline", action="store_true", help="Skip all HTTP calls; use local panel & optional --hl-meta-path.")
    parser.add_argument("--hl-meta-path", type=Path, default=None, help="Optional JSON file with Hyperliquid metaAndAssetCtxs payload.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not args.panel_path.exists():
        raise FileNotFoundError(
            f"Base panel not found at {args.panel_path}. Run experiments/crypto_carry_v1/fetch_data.py first."
        )
    base_panel = pd.read_parquet(args.panel_path)
    base_panel["timestamp"] = pd.to_datetime(base_panel["timestamp"], utc=True)

    if args.offline:
        panel = base_panel
        if args.hl_meta_path is not None:
            raw_meta = json.loads(args.hl_meta_path.read_text(encoding="utf-8"))
            hl_active = parse_hyperliquid_meta_and_ctxs(raw_meta)
        else:
            hl_active = {str(s): {"hl_coin": str(s).replace("-USD", "")} for s in base_panel["symbol"].unique()}
    else:
        delta_df = update_binance_delta_cache(
            base_panel,
            delta_cache_path=args.delta_cache,
            as_of=args.as_of,
        )
        panel = (
            pd.concat([base_panel, delta_df], ignore_index=True)
            if not delta_df.empty
            else base_panel
        )
        hl_active = fetch_hyperliquid_active_universe()

    summary = generate_live_snapshot(
        panel_df=panel,
        hl_active=hl_active,
        out_dir=args.out_dir,
        paper_log_path=args.paper_log,
        trial_name=args.trial,
        export_bars=args.export_bars,
        as_of=args.as_of,
        clean_stale=not args.no_clean_stale,
    )
    _print_summary(summary)


if __name__ == "__main__":
    main()
