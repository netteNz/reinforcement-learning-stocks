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
  - `data/paper_logs/hyperliquid_carry_v1.jsonl` (append-only, first write wins per
    `(as_of_utc, trial_name, rule_version)`; each entry records `prices_at_utc` and unrounded
    `hl_marks` so `scripts/score_paper_log.py` can price it later)

Eligibility:
  - Hyperliquid 30-day rolling average `quote_volume >= $1,000,000` and `>= 30` prior bars
    (reusing `experiments/hyperliquid_carry_v1/spec.py` constants).
  - Live 24h `hl_day_ntl_vlm < $1M` is reported as a warning only — never gated on.
  - Held 3-day tranche legs that lose eligibility mid-tranche remain until rolloff and are
    labeled `tranche_rolloff: true` / `reason: "tranche_rolloff_ineligible"` with `null` score.

Usage:
    python scripts/live_carry_snapshot.py
    python scripts/live_carry_snapshot.py --trial b30_hedged_t3_vt15 --as-of 2026-12-26 --out-dir tmp/sig --paper-log tmp/paper.jsonl
    python scripts/live_carry_snapshot.py --offline --panel-path path/to/panel.parquet --hl-candles-path path/to/hl.parquet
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
from experiments.crypto_carry_v1.spec import (
    compute_forward_total_return,
    compute_realized_return,
)
from experiments.crypto_carry_v2.spec import V1_PANEL_PATH, attach_causal_risk_columns
from experiments.crypto_carry_v3.spec import (
    HEDGE_SYMBOL,
    CryptoCarryV3Spec,
    attach_causal_btc_betas,
)
from experiments.hyperliquid_carry_v1.cross_venue_check import OUT_PATH as CROSS_VENUE_CHECK_CSV
from experiments.hyperliquid_carry_v1.fetch_data import (
    INFO_URL as HL_INFO_URL,
    hl_to_dashboard_symbol,
    parse_hl_candles,
)
from experiments.hyperliquid_carry_v1.spec import (
    HL_PANEL_PATH,
    MIN_AVG_QUOTE_VOL_30D as MIN_HL_AVG_QUOTE_VOL_30D,
    MIN_PRIOR_BARS as MIN_HL_PRIOR_BARS,
)
from src.research.contract import (
    REALIZED_RETURN_COL,
    build_signal_export_v2,
    write_rankings_export,
    write_signal_export_v2,
)
from src.research.validation import long_short_bucket_metrics

LIVE_EXP_ID = "hyperliquid_carry_live"
VENUE_NAME = "hyperliquid"
SIGNAL_ORACLE_NAME = "binance_vision_keyless"
DEFAULT_TRIAL = "b30_hedged_t3_vt15"
PAPER_RULE_VERSION = "hl_elig_30d_1m_v2"
LEGACY_PAPER_RULE_VERSION = "v1"
DEFAULT_OUT_DIR = ROOT_DIR / "data" / "dashboard_signals"
DEFAULT_PAPER_LOG = ROOT_DIR / "data" / "paper_logs" / "hyperliquid_carry_v1.jsonl"
DEFAULT_DELTA_CACHE = V1_PANEL_PATH.with_name("live_delta_1d.parquet")
DEFAULT_HL_CANDLE_CACHE = HL_PANEL_PATH.with_name("live_hl_candles_1d.parquet")
BINANCE_VISION_BASE = "https://data.binance.vision/data/futures/um"

# Binance USD-M perp default interest rate per 8h funding interval (1 bp).
_BINANCE_INTEREST_RATE_8H = 0.0001
_BINANCE_CLAMP = 0.0005
# A coin whose newest bar is within this many days of the target is retried from its own last bar.
# Longer gaps are treated as delistings, so dead coins don't trigger hundreds of 404s per run.
_LAG_LOOKBACK_DAYS = 7


def _download_zip_csv_bytes(
    client: httpx.Client,
    url: str,
    retries: int = 3,
) -> bytes | None:
    """Return a Binance Vision archive's inner CSV bytes, or None only when it is a real 404.

    Fails closed: any other HTTP status, transport error, or bad/empty ZIP raises RuntimeError after
    `retries` attempts, so an outage can never be mistaken for "not published yet".
    """
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = client.get(url)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                names = zf.namelist()
                if not names:
                    raise zipfile.BadZipFile("archive contains no files")
                return zf.read(names[0])
        except (httpx.HTTPError, zipfile.BadZipFile) as exc:
            last_err = exc
            if attempt < retries - 1:
                time.sleep(0.3 * (2 ** attempt))
    raise RuntimeError(
        f"Binance Vision download failed after {retries} attempts: {url} "
        f"({type(last_err).__name__}: {last_err})"
    ) from last_err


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
        f_url = f"{BINANCE_VISION_BASE}/monthly/fundingRate/{raw_symbol}/{raw_symbol}-fundingRate-{ym}.zip"
        p_url = f"{BINANCE_VISION_BASE}/monthly/premiumIndexKlines/{raw_symbol}/1d/{raw_symbol}-1d-{ym}.zip"
        k_bytes = _download_zip_csv_bytes(client, k_url)
        if k_bytes is None:
            continue
        f_bytes = _download_zip_csv_bytes(client, f_url)
        p_bytes = _download_zip_csv_bytes(client, p_url)
        if f_bytes is None or p_bytes is None:
            # Monthly files are published separately; use the daily archives until all three exist.
            continue
        k_df, _ = parse_kline_csv_bytes(k_bytes)
        p_df = parse_premium_csv_bytes(p_bytes)
        if k_df.empty or p_df.empty:
            continue
        kline_parts.append(k_df)
        funding_bytes_parts.append(f_bytes)
        prem_1d_parts.append(p_df)
        covered_months.add(ym)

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

    frame = assemble_symbol_frame(klines_df, funding_df, prem_df, raw_symbol)
    # A price bar without funding or basis is only partly published. Rolling score features would
    # silently average fewer days, so treat it like a missing bar and let the caller decide.
    return frame.dropna(subset=["funding_1d", "basis_close"]).reset_index(drop=True)


def _check_published_coverage(
    known: pd.DataFrame,
    required_symbols: set[str],
    expected_date: pd.Timestamp,
) -> None:
    """Raise if the newest Binance day is only partly published; report if it is older than expected."""
    latest = pd.Timestamp(known["timestamp"].max())
    present = set(known.loc[known["timestamp"] == latest, "symbol"])
    # Compare with the previous day only: a real delisting then blocks one book date, not every later one.
    previous = set(known.loc[known["timestamp"] == latest - pd.Timedelta(days=1), "symbol"])
    missing = sorted((previous & required_symbols) - present)
    if missing:
        raise RuntimeError(
            f"Binance Vision data for {latest.strftime('%Y-%m-%d')} is incomplete: {len(missing)} "
            f"tradable coin(s) with a bar the previous day have none [{', '.join(missing)}]. "
            f"Cache not written; rerun later, or pass an earlier --as-of."
        )
    if latest < expected_date:
        print(
            f"  [STALE] Binance Vision has not published {expected_date.strftime('%Y-%m-%d')} for any "
            f"coin yet; newest available date is {latest.strftime('%Y-%m-%d')}, so the book will be "
            f"dated {latest.strftime('%Y-%m-%d')}.",
            flush=True,
        )


def update_binance_delta_cache(
    base_panel: pd.DataFrame,
    delta_cache_path: Path = DEFAULT_DELTA_CACHE,
    symbols: tuple[str, ...] = UNIVERSE_56,
    max_workers: int = 16,
    as_of: str | None = None,
    required_symbols: set[str] | None = None,
    now_utc: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Incrementally fetch missing Binance Vision daily/monthly rows after base_panel.

    Fails closed: raises without writing the cache if any symbol's download fails, or if the newest
    day is missing for a coin in `required_symbols` (dashboard symbols tradable on Hyperliquid;
    default all) that had a bar the day before. BTC-USD is always required.
    """
    base_max_ts = pd.to_datetime(base_panel["timestamp"], utc=True).max()
    cached_delta = pd.DataFrame()
    if delta_cache_path.exists():
        cached_delta = pd.read_parquet(delta_cache_path)
        if not cached_delta.empty:
            cached_delta["timestamp"] = pd.to_datetime(cached_delta["timestamp"], utc=True)

    today_utc = (now_utc if now_utc is not None else pd.Timestamp.now(tz="UTC")).floor("D")
    target_end = (
        min(pd.Timestamp(as_of, tz="UTC").floor("D"), today_utc - pd.Timedelta(days=1))
        if as_of
        else today_utc - pd.Timedelta(days=1)
    )

    if base_max_ts >= target_end:
        return cached_delta  # Entirely inside the frozen base panel.

    if required_symbols is None:
        required_symbols = {binance_to_dashboard_symbol(sym) for sym in symbols}
    required_symbols = set(required_symbols) | {HEDGE_SYMBOL}

    def _known_bars(delta: pd.DataFrame) -> pd.DataFrame:
        cols = ["symbol", "timestamp"]
        bars = pd.concat([base_panel[cols], delta[cols]] if not delta.empty else [base_panel[cols]])
        bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
        return bars.loc[bars["timestamp"] <= target_end]

    known = _known_bars(cached_delta)
    last_known_ts = pd.Timestamp(known["timestamp"].max())
    last_by_sym = known.groupby("symbol")["timestamp"].max().to_dict()
    first_delta_day = base_max_ts + pd.Timedelta(days=1)
    lag_floor = target_end - pd.Timedelta(days=_LAG_LOOKBACK_DAYS)

    # Re-fetch one overlapping day so trailing fwd_funding_1d stays complete. Coins that recently
    # fell behind the others restart from their own last bar, so a rerun repairs a partial cache.
    default_start = max(first_delta_day, last_known_ts)
    starts: dict[str, pd.Timestamp] = {}
    for raw_sym in symbols:
        last_ts = last_by_sym.get(binance_to_dashboard_symbol(raw_sym))
        if last_ts is not None and lag_floor <= last_ts < last_known_ts:
            starts[raw_sym] = max(first_delta_day, last_ts)
        elif last_known_ts < target_end:
            starts[raw_sym] = default_start
    if not starts:
        return cached_delta

    # Only probe completed monthly archives prior to today's UTC month.
    current_ym = today_utc.strftime("%Y-%m")

    def _months_from(start: pd.Timestamp) -> list[str]:
        months = pd.period_range(start=start.strftime("%Y-%m"), end=target_end.strftime("%Y-%m"), freq="M")
        return [p.strftime("%Y-%m") for p in months if p.strftime("%Y-%m") < current_ym]

    print(
        f"Syncing Binance Vision delta: {min(starts.values()).strftime('%Y-%m-%d')}..{target_end.strftime('%Y-%m-%d')} "
        f"(months={_months_from(min(starts.values()))}, symbols={len(starts)})...",
        flush=True,
    )
    t0 = time.monotonic()
    parts: list[pd.DataFrame] = []
    failed: list[tuple[str, Exception]] = []
    limits = httpx.Limits(max_connections=max_workers * 2, max_keepalive_connections=max_workers)
    with httpx.Client(
        timeout=15.0,
        limits=limits,
        headers={"User-Agent": "rl-stocks-live-oracle/1.0"},
        follow_redirects=True,
    ) as client:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {
                pool.submit(_fetch_symbol_delta, client, sym, _months_from(start), start, target_end): sym
                for sym, start in starts.items()
            }
            for fut in concurrent.futures.as_completed(futs):
                sym = futs[fut]
                try:
                    df_sym = fut.result()
                    if not df_sym.empty:
                        parts.append(df_sym)
                except Exception as exc:
                    failed.append((sym, exc))
    if failed:
        failed.sort(key=lambda pair: pair[0])
        first_exc = failed[0][1]
        raise RuntimeError(
            f"Binance Vision delta fetch failed for {len(failed)} symbol(s) "
            f"[{', '.join(sym for sym, _ in failed)}]; cache not written. First error: {first_exc}"
        ) from first_exc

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
        _check_published_coverage(_known_bars(combined), required_symbols, target_end)
        delta_cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = delta_cache_path.with_suffix(".parquet.tmp")
        combined.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, delta_cache_path)
        print(
            f"  Synced {len(new_delta)} new rows across {len(parts)}/{len(starts)} symbols "
            f"in {elapsed:.1f}s (cache total={len(combined)}, max={combined['timestamp'].max().strftime('%Y-%m-%d')})",
            flush=True,
        )
        return combined

    _check_published_coverage(known, required_symbols, target_end)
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
        dash_sym = hl_to_dashboard_symbol(coin)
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


_HL_CANDLE_COLS = ("timestamp", "symbol", "raw_symbol", "close", "volume", "quote_volume")


def _normalize_hl_candles(df: pd.DataFrame, *, today_utc: pd.Timestamp) -> pd.DataFrame:
    """Normalize Hyperliquid daily candles and drop unfinished UTC days (>= today_utc)."""
    if df.empty:
        return pd.DataFrame(columns=list(_HL_CANDLE_COLS))
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True).dt.floor("D")
    if "symbol" not in out.columns and "raw_symbol" in out.columns:
        out["symbol"] = out["raw_symbol"].astype(str).map(hl_to_dashboard_symbol)
    if "raw_symbol" not in out.columns:
        out["raw_symbol"] = out["symbol"].astype(str).str.replace("-USD", "", regex=False)
    for col in ("close", "volume", "quote_volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.loc[out["timestamp"] < today_utc, list(_HL_CANDLE_COLS)]
    out = out.dropna(subset=["timestamp", "symbol", "quote_volume"])
    out = (
        out.drop_duplicates(subset=["symbol", "timestamp"], keep="last")
        .sort_values(["timestamp", "symbol"], kind="mergesort")
        .reset_index(drop=True)
    )
    return out


def load_seed_hl_candles(
    seed_path: Path = HL_PANEL_PATH,
    cache_path: Path | None = None,
    *,
    now_utc: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Load cached Hyperliquid daily candles, always stripping unfinished UTC days."""
    today_utc = (now_utc if now_utc is not None else pd.Timestamp.now(tz="UTC")).floor("D")
    frames: list[pd.DataFrame] = []
    for path in (seed_path, cache_path):
        if path is not None and path.exists():
            raw = pd.read_parquet(path)
            frames.append(_normalize_hl_candles(raw, today_utc=today_utc))
    if not frames:
        return pd.DataFrame(columns=list(_HL_CANDLE_COLS))
    combined = pd.concat(frames, ignore_index=True)
    return _normalize_hl_candles(combined, today_utc=today_utc)


def update_hl_candles_cache(
    coins: list[str],
    *,
    seed_path: Path = HL_PANEL_PATH,
    cache_path: Path = DEFAULT_HL_CANDLE_CACHE,
    as_of: str | None = None,
    now_utc: pd.Timestamp | None = None,
    max_workers: int = 4,
    retry_backoff_s: float = 0.4,
) -> pd.DataFrame:
    """Incrementally update closed Hyperliquid 1d candles, refetching the last cached bar.

    Always drops unfinished UTC bars (`timestamp >= today_utc`) both on load and after fetch so
    partial intraday volume bars (like an in-progress UTC candle) never enter the 30d ADV.
    Fails closed: if any coin exhausts retries on HTTP/JSON/schema errors, raises RuntimeError
    without writing `cache_path`. A 200 OK response lacking the newest closed bar is logged and treated as
    ineligible rather than a fetch failure.
    """
    today_utc = (now_utc if now_utc is not None else pd.Timestamp.now(tz="UTC")).floor("D")
    target_end = today_utc
    if as_of:
        as_of_next = pd.Timestamp(as_of, tz="UTC").floor("D") + pd.Timedelta(days=1)
        target_end = min(target_end, as_of_next)
    end_ms = int(target_end.timestamp() * 1000) - 1

    cached = load_seed_hl_candles(seed_path=seed_path, cache_path=cache_path, now_utc=today_utc)
    last_by_sym = (
        cached.groupby("symbol")["timestamp"].max().to_dict() if not cached.empty else {}
    )
    default_start_ms = int(pd.Timestamp("2023-01-01", tz="UTC").timestamp() * 1000)

    def _fetch_one(raw_coin: str) -> pd.DataFrame:
        sym = hl_to_dashboard_symbol(raw_coin)
        last_ts = last_by_sym.get(sym)
        # Always refetch from the last cached complete UTC bar inclusive to heal any stale partial bar.
        start_ms = int(pd.Timestamp(last_ts).timestamp() * 1000) if last_ts is not None else default_start_ms
        if start_ms > end_ms:
            return pd.DataFrame(columns=list(_HL_CANDLE_COLS))
        payload = {
            "type": "candleSnapshot",
            "req": {
                "coin": raw_coin,
                "interval": "1d",
                "startTime": start_ms,
                "endTime": end_ms,
            },
        }
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                with httpx.Client(
                    timeout=15.0,
                    headers={"User-Agent": "rl-stocks-live-oracle/1.0"},
                    follow_redirects=True,
                ) as client:
                    resp = client.post(HL_INFO_URL, json=payload)
                    resp.raise_for_status()
                    raw_candles = resp.json()
                if not isinstance(raw_candles, list):
                    raise ValueError(
                        f"Unexpected candleSnapshot payload type for {raw_coin}: {type(raw_candles).__name__}"
                    )
                parsed = parse_hl_candles(raw_candles, raw_coin)
                if raw_candles and parsed.empty:
                    raise ValueError(f"Unparseable non-empty candleSnapshot payload for {raw_coin}")
                norm = _normalize_hl_candles(parsed, today_utc=today_utc)
                # Requests start at the last cached bar, so a lagging coin returns that old bar
                # rather than an empty list; compare dates instead of testing for empty.
                newest = norm["timestamp"].max() if not norm.empty else None
                expected = target_end - pd.Timedelta(days=1)
                if newest is None or newest < expected:
                    newest_txt = newest.strftime("%Y-%m-%d") if newest is not None else "none"
                    print(
                        f"  [HL candles] {raw_coin}: 200 OK with no closed daily bar for "
                        f"{expected.strftime('%Y-%m-%d')} (newest returned: {newest_txt}); "
                        f"treating missing bars as ineligible.",
                        flush=True,
                    )
                return norm
            except (httpx.HTTPError, ValueError) as exc:
                last_err = exc
                if attempt < 2 and retry_backoff_s > 0.0:
                    time.sleep(retry_backoff_s * (2 ** attempt))
        raise RuntimeError(
            f"Hyperliquid candleSnapshot fetch failed for {raw_coin} after 3 attempts: {last_err}"
        ) from last_err

    fetched_frames: list[pd.DataFrame] = []
    failed: list[tuple[str, Exception]] = []
    if coins:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(_fetch_one, coin): coin for coin in coins}
            for fut, coin in futures.items():
                try:
                    df = fut.result()
                except Exception as exc:
                    failed.append((coin, exc))
                else:
                    if not df.empty:
                        fetched_frames.append(df)
    if failed:
        failed_sorted = sorted(failed, key=lambda pair: pair[0])
        failed_coins = ", ".join(coin for coin, _ in failed_sorted)
        first_exc = failed_sorted[0][1]
        raise RuntimeError(
            f"Hyperliquid candleSnapshot fetch failed for {len(failed_sorted)} coin(s) "
            f"[{failed_coins}]: {first_exc}"
        ) from first_exc

    all_frames = [cached] + fetched_frames if not cached.empty else fetched_frames
    if not all_frames:
        return pd.DataFrame(columns=list(_HL_CANDLE_COLS))

    combined = _normalize_hl_candles(pd.concat(all_frames, ignore_index=True), today_utc=today_utc)
    if not combined.empty:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
        combined.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, cache_path)
    return combined


def compute_hl_eligibility(
    hl_candles_df: pd.DataFrame,
    *,
    now_utc: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Compute strictly causal Hyperliquid 30d ADV >= $1M & >= 30 bars eligibility per coin-day."""
    today_utc = (now_utc if now_utc is not None else pd.Timestamp.now(tz="UTC")).floor("D")
    clean = _normalize_hl_candles(hl_candles_df, today_utc=today_utc)
    cols = ["timestamp", "symbol", "hl_bar_num", "hl_qvol_30d", "hl_eligible"]
    if clean.empty:
        return pd.DataFrame(columns=cols)
    ordered = clean.sort_values(["symbol", "timestamp"], kind="mergesort").reset_index(drop=True)
    grp = ordered.groupby("symbol", sort=False)
    ordered["hl_bar_num"] = grp.cumcount() + 1
    ordered["hl_qvol_30d"] = grp["quote_volume"].transform(
        lambda s: s.rolling(MIN_HL_PRIOR_BARS, min_periods=MIN_HL_PRIOR_BARS).mean()
    )
    ordered["hl_eligible"] = (
        (ordered["hl_bar_num"] >= MIN_HL_PRIOR_BARS)
        & (ordered["hl_qvol_30d"] >= MIN_HL_AVG_QUOTE_VOL_30D)
    )
    return ordered[cols]


def _load_cross_venue_metrics(
    trial_name: str,
    cfg: Any,
    *,
    eligibility_verified: bool,
    cross_venue_csv_path: Path = CROSS_VENUE_CHECK_CSV,
) -> dict[str, Any]:
    """Return honest cross-venue research_metrics (null unless trial matches verified benchmark).

    Never stamps Binance-on-Binance `crypto_carry_v3` leaderboard values under a Hyperliquid label.
    Only `b30_hedged_t3_vt15` receives the HL-eligible `cross_venue_check.csv` figures; every
    other trial receives `null` (`None`) numeric metrics.
    """
    metrics: dict[str, Any] = {
        "trial_name": trial_name,
        "venue": VENUE_NAME,
        "signal_oracle": SIGNAL_ORACLE_NAME,
        "rule_version": PAPER_RULE_VERSION,
        "eligibility_verified": bool(eligibility_verified),
        "post_hoc": True,
        "mean_ic": None,
        "ic_ir": None,
        "gross_sharpe": None,
        "net_sharpe": None,
        "net_sharpe_19bp": None,
        "max_drawdown": None,
        "cum_return_net": None,
        "avg_turnover": None,
        "btc_beta": None,
        "dsr": None,
        "n_periods": None,
        "holdout_start": str(cfg.holdout_start),
        "holdout_unlocked": False,
    }
    if trial_name != DEFAULT_TRIAL or not cross_venue_csv_path.exists():
        return metrics

    df = pd.read_csv(cross_venue_csv_path)
    sub = df.loc[
        (df["case"] == "same_coin_days")
        & (df["signal"] == "binance")
        & (df["variant"] == "carry_taker")
    ]
    row_10 = sub.loc[sub["cost"] == "10bp"]
    row_19 = sub.loc[sub["cost"] == "19bp"]
    if not row_10.empty:
        r = row_10.iloc[0]
        metrics["gross_sharpe"] = round(float(r["gross_sharpe"]), 4)
        metrics["net_sharpe"] = round(float(r["net_sharpe"]), 4)
        metrics["max_drawdown"] = round(float(r["max_drawdown"]), 4)
        metrics["cum_return_net"] = round(float(r["cum_return_net"]), 4)
        metrics["avg_turnover"] = round(float(r["avg_turnover"]), 4)
        metrics["n_periods"] = int(r["n_periods"])
    if not row_19.empty:
        metrics["net_sharpe_19bp"] = round(float(row_19.iloc[0]["net_sharpe"]), 4)
    return metrics


def _paper_entry_key(obj: dict[str, Any]) -> tuple[str, str, str]:
    rv = obj.get("rule_version")
    norm_rv = str(rv).strip() if rv is not None and str(rv).strip() else LEGACY_PAPER_RULE_VERSION
    return (str(obj.get("as_of_utc", "")), str(obj.get("trial_name", "")), norm_rv)


def _append_paper_log(path: Path, entry: dict[str, Any]) -> bool:
    """Append one JSONL line unless `(as_of_utc, trial_name, rule_version)` is already logged.

    First write wins: the original entry holds the prices that were available when the book was
    first published, so a rerun must not touch it. Existing bytes are never rewritten. Returns
    True if a line was appended. Raises on a corrupt line rather than skipping it.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    key = _paper_entry_key(entry)
    existing = path.read_bytes() if path.exists() else b""
    for line_no, raw_line in enumerate(existing.split(b"\n"), start=1):
        if not raw_line.strip():
            continue
        try:
            parsed = json.loads(raw_line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Corrupt paper log {path} at line {line_no}: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"Corrupt paper log {path} at line {line_no}: not a JSON object")
        if _paper_entry_key(parsed) == key:
            print(f"Paper log: {key[0]} {key[1]} {key[2]} already logged; keeping the original.")
            return False
    line = json.dumps(entry, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n"
    if existing and not existing.endswith(b"\n"):
        line = b"\n" + line
    with open(path, "ab") as f:
        f.write(line)
    return True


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
    hl_candles_df: pd.DataFrame | None = None,
    allow_unverified_offline: bool = False,
    out_dir: Path = DEFAULT_OUT_DIR,
    paper_log_path: Path = DEFAULT_PAPER_LOG,
    trial_name: str = DEFAULT_TRIAL,
    export_bars: int = 365,
    as_of: str | None = None,
    clean_stale: bool = True,
    cross_venue_csv_path: Path = CROSS_VENUE_CHECK_CSV,
    now_utc: pd.Timestamp | None = None,
    prices_at_utc: str | None = None,
) -> dict[str, Any]:
    """Compute causal Cross-Venue Oracle live book and write dashboard + paper-log outputs."""
    spec = CryptoCarryV3Spec()
    cfg = next((c for c in spec.default_configs(smoke=False) if c.params.get("name") == trial_name), None)
    if cfg is None:
        available = [str(c.params.get("name")) for c in spec.default_configs(smoke=False)]
        raise ValueError(f"Unknown trial {trial_name!r}; available: {available}")

    if hl_candles_df is None and not allow_unverified_offline:
        raise ValueError(
            "Hyperliquid daily candles are required to verify 30d $1M / 30-bar eligibility. "
            "Pass --hl-candles-path (or --allow-unverified-offline to explicitly bypass)."
        )
    eligibility_verified = hl_candles_df is not None

    panel = panel_df.copy()
    panel["timestamp"] = pd.to_datetime(panel["timestamp"], utc=True)
    as_of_cutoff = pd.Timestamp(as_of, tz="UTC").floor("D") if as_of else None
    if as_of_cutoff is not None:
        panel = panel.loc[panel["timestamp"] <= as_of_cutoff].copy()
    panel = (
        panel.drop_duplicates(subset=["symbol", "timestamp"], keep="last")
        .sort_values(["timestamp", "symbol"], kind="mergesort")
        .reset_index(drop=True)
    )
    if panel.empty:
        raise ValueError("Input panel is empty after applying --as-of filter")
    latest_panel_ts = pd.Timestamp(panel["timestamp"].max())

    panel["fwd_return"] = compute_forward_total_return(panel, horizon_days=1)
    panel[REALIZED_RETURN_COL] = compute_realized_return(panel, horizon_days=1)
    panel = attach_causal_risk_columns(panel)
    panel = attach_causal_btc_betas(panel, windows=(30, 60), hedge_symbol=HEDGE_SYMBOL)

    X = spec.compute_features(panel, cfg)
    scores = spec.fit_predict(X.iloc[:0], pd.Series(dtype=float), X, cfg)
    scored_all = panel.assign(score=scores)

    # Without a scored BTC row on the book date the beta hedge would silently become zero.
    btc_scored = scored_all.loc[
        (scored_all["symbol"] == HEDGE_SYMBOL) & (scored_all["timestamp"] == latest_panel_ts), "score"
    ]
    if btc_scored.empty or not np.isfinite(btc_scored.astype(float)).all():
        reason = "bar" if btc_scored.empty else "valid score"
        raise ValueError(
            f"Binance {HEDGE_SYMBOL} has no {reason} for book date "
            f"{latest_panel_ts.strftime('%Y-%m-%d')}; refusing to publish unhedged book"
        )

    # Restrict execution universe to active Hyperliquid perps (always retaining BTC-USD hedge).
    allowed_syms = set(hl_active.keys()) | {HEDGE_SYMBOL}
    hl_scored = scored_all.loc[scored_all["symbol"].isin(allowed_syms)].copy()
    elig_df: pd.DataFrame | None = None
    if eligibility_verified and hl_candles_df is not None:
        hl_c = hl_candles_df.copy()
        hl_c["timestamp"] = pd.to_datetime(hl_c["timestamp"], utc=True).dt.floor("D")
        if as_of_cutoff is not None:
            hl_c = hl_c.loc[hl_c["timestamp"] <= as_of_cutoff]
        elig_df = compute_hl_eligibility(hl_c, now_utc=now_utc)
        hl_scored = hl_scored.merge(elig_df, on=["timestamp", "symbol"], how="left")
        hl_scored["hl_bar_num"] = hl_scored["hl_bar_num"].fillna(0).astype(int)
        hl_scored["hl_qvol_30d"] = pd.to_numeric(hl_scored["hl_qvol_30d"], errors="coerce")
        hl_scored["hl_eligible"] = hl_scored["hl_eligible"].eq(True)
    else:
        hl_scored["hl_bar_num"] = 0
        hl_scored["hl_qvol_30d"] = np.nan
        hl_scored["hl_eligible"] = True

    # Mask ineligible coin-days to NaN score WITHOUT dropping rows, so held 3-day tranche legs
    # retain their decaying weights, real returns, and beta until rolloff (matching PR #11).
    hl_scored["score"] = hl_scored["score"].where(hl_scored["hl_eligible"])

    if hl_scored["score"].notna().sum() == 0:
        raise ValueError("No eligible Binance-scored symbols overlap with Hyperliquid 30d $1M / 30-bar universe")

    latest_ts = pd.Timestamp(hl_scored.loc[hl_scored["score"].notna(), "timestamp"].max())
    if latest_ts < latest_panel_ts:
        raise ValueError(
            f"Carry Book date {latest_ts.strftime('%Y-%m-%d')} is earlier than latest Binance "
            f"panel date {latest_panel_ts.strftime('%Y-%m-%d')}; refusing to publish stale book"
        )
    if eligibility_verified and elig_df is not None:
        btc_elig_row = elig_df.loc[
            (elig_df["symbol"] == HEDGE_SYMBOL) & (elig_df["timestamp"] == latest_ts)
        ]
        if btc_elig_row.empty:
            raise ValueError(
                f"Hyperliquid {HEDGE_SYMBOL} has no closed daily candle for book date "
                f"{latest_ts.strftime('%Y-%m-%d')}; refusing to publish unhedged book"
            )
        if cfg.beta_hedge_symbol == HEDGE_SYMBOL and not bool(btc_elig_row["hl_eligible"].iloc[0]):
            raise ValueError(
                f"Hyperliquid {HEDGE_SYMBOL} is ineligible on book date "
                f"{latest_ts.strftime('%Y-%m-%d')}; refusing to drop BTC beta hedge"
            )
    hl_scored = hl_scored.loc[hl_scored["timestamp"] <= latest_ts].copy()
    _, weights_df = long_short_bucket_metrics(
        hl_scored,
        target_col=REALIZED_RETURN_COL,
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

    hl_scored["rank_pct"] = hl_scored.groupby("timestamp")["score"].rank(pct=True, na_option="keep")
    w_merge = weights_df[["timestamp", "symbol", "target_weight", "btc_hedge_weight", "vol_scale"]].copy()
    w_merge["timestamp"] = pd.to_datetime(w_merge["timestamp"], utc=True)
    hl_scored = hl_scored.merge(w_merge, on=["timestamp", "symbol"], how="left")
    hl_scored["target_weight"] = hl_scored["target_weight"].fillna(0.0).astype(float)
    hl_scored["btc_hedge_weight"] = hl_scored["btc_hedge_weight"].fillna(0.0).astype(float)
    hl_scored["vol_scale"] = hl_scored["vol_scale"].fillna(1.0).astype(float)

    # Acceptance invariant: no newly selected (scored) leg may fail the 30d HL rule.
    if eligibility_verified:
        bad_scored = hl_scored.loc[hl_scored["score"].notna() & (~hl_scored["hl_eligible"])]
        if not bad_scored.empty:
            raise AssertionError(f"Ineligible Hyperliquid rows remained scored: {len(bad_scored)}")

    research_metrics = _load_cross_venue_metrics(
        trial_name,
        cfg,
        eligibility_verified=eligibility_verified,
        cross_venue_csv_path=cross_venue_csv_path,
    )

    latest_all = hl_scored.loc[hl_scored["timestamp"] == latest_ts].copy()
    latest_df = latest_all.loc[
        latest_all["score"].notna() | (latest_all["target_weight"].abs() > 1e-6)
    ].sort_values(["target_weight", "score"], ascending=[False, False], na_position="last")

    active_exported_syms = set(latest_df["symbol"].astype(str).unique())
    removed_files = _clean_stale_exports(out_dir, active_exported_syms) if clean_stale else []

    # Export trailing `export_bars` daily bars per active/eligible/rolloff symbol.
    unique_ts = np.sort(hl_scored["timestamp"].unique())
    min_export_ts = unique_ts[-export_bars] if len(unique_ts) > export_bars else unique_ts[0]
    export_slice = hl_scored.loc[
        (hl_scored["timestamp"] >= min_export_ts)
        & (hl_scored["symbol"].isin(active_exported_syms))
    ]

    for sym, grp in export_slice.groupby("symbol", sort=True):
        grp_sorted = grp.sort_values("timestamp")
        sigs = []
        for rec in grp_sorted.itertuples(index=False):
            tw = float(rec.target_weight)
            hw = float(rec.btc_hedge_weight)
            action = 1 if tw > 1e-6 else (-1 if tw < -1e-6 else 0)
            is_scored = bool(np.isfinite(rec.score))
            has_rank = bool(np.isfinite(rec.rank_pct))
            score_val = round(float(rec.score), 6) if is_scored else None
            rank_val = round(float(rec.rank_pct), 4) if has_rank else None
            conf_val = round(min(max(float(rec.rank_pct), 0.0), 1.0), 4) if has_rank else None
            if str(sym) == HEDGE_SYMBOL and abs(hw) > 1e-6 and abs(tw - hw) < 1e-5:
                reason = "beta_hedge_overlay"
            elif action != 0 and not bool(rec.hl_eligible):
                reason = "tranche_rolloff_ineligible"
            else:
                reason = "live_cross_venue_oracle"
            sigs.append(
                {
                    "date": int(pd.Timestamp(rec.timestamp).timestamp()),
                    "price": float(rec.close),
                    "action": action,
                    "target_weight": round(tw, 6),
                    "confidence": conf_val,
                    "signal_score": score_val,
                    "rank_pct": rank_val,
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

    w_latest = weights_df.loc[pd.to_datetime(weights_df["timestamp"], utc=True) == latest_ts]
    latest_hedge_w = float(w_latest["btc_hedge_weight"].iloc[0]) if not w_latest.empty else 0.0
    latest_vol_scale = float(w_latest["vol_scale"].iloc[0]) if not w_latest.empty else 1.0
    as_of_utc = pd.Timestamp(latest_ts).strftime("%Y-%m-%dT%H:%M:%SZ")

    rankings_rows: list[dict[str, Any]] = []
    positions_log: list[dict[str, Any]] = []
    for rec in latest_df.itertuples(index=False):
        sym = str(rec.symbol)
        tw = float(rec.target_weight)
        hw = float(rec.btc_hedge_weight)
        action = 1 if tw > 1e-6 else (-1 if tw < -1e-6 else 0)
        is_scored = bool(np.isfinite(rec.score))
        has_rank = bool(np.isfinite(rec.rank_pct))
        is_elig = bool(rec.hl_eligible)
        if sym == HEDGE_SYMBOL and abs(hw) > 1e-6 and abs(tw - hw) < 1e-5:
            side = "HEDGE"
        elif action > 0:
            side = "LONG"
        elif action < 0:
            side = "SHORT"
        else:
            side = "FLAT"

        is_rolloff = bool(action != 0 and not is_elig and side != "HEDGE")
        meta = hl_active.get(sym, {})
        day_vlm_raw = meta.get("hl_day_ntl_vlm")
        day_vlm = round(float(day_vlm_raw), 2) if day_vlm_raw is not None and np.isfinite(float(day_vlm_raw)) else None
        qvol_30d = round(float(rec.hl_qvol_30d), 2) if np.isfinite(rec.hl_qvol_30d) else None
        row = {
            "symbol": sym,
            "side": side,
            "action": action,
            "target_weight": round(tw, 6),
            "score": round(float(rec.score), 6) if is_scored else None,
            "rank_pct": round(float(rec.rank_pct), 4) if has_rank else None,
            "close": round(float(rec.close), 6),
            "hl_eligible": is_elig,
            "tranche_rolloff": is_rolloff,
            "hl_qvol_30d": qvol_30d,
            "hl_mark_px": round(float(meta["hl_mark_px"]), 6) if "hl_mark_px" in meta else None,
            "hl_funding_1h": round(float(meta["hl_funding_1h"]), 8) if "hl_funding_1h" in meta else None,
            "hl_day_ntl_vlm": day_vlm,
            "low_24h_vol_warning": bool(day_vlm is not None and day_vlm < MIN_HL_AVG_QUOTE_VOL_30D),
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
                    "hl_eligible": is_elig,
                    "tranche_rolloff": is_rolloff,
                    "hl_qvol_30d": qvol_30d,
                    "hl_mark_px": row["hl_mark_px"],
                    "hl_funding_1h": row["hl_funding_1h"],
                    "low_24h_vol_warning": row["low_24h_vol_warning"],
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
            rule_version=PAPER_RULE_VERSION,
            eligibility_verified=eligibility_verified,
        )

    # Every tradable coin, not just held ones: a position that leaves the book still needs an exit
    # price. `hl_coin` is kept because API coin names are case sensitive (e.g. `kPEPE`).
    hl_marks: dict[str, dict[str, Any]] = {}
    for sym in sorted(set(panel["symbol"].astype(str)) & set(hl_active)):
        meta = hl_active[sym]
        mark = float(meta.get("hl_mark_px") or 0.0)
        if np.isfinite(mark) and mark > 0.0:
            hl_marks[sym] = {"hl_coin": str(meta["hl_coin"]), "mark_px": mark}

    paper_entry = {
        "logged_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "as_of_utc": as_of_utc,
        "exp_id": LIVE_EXP_ID,
        "trial_name": trial_name,
        "rule_version": PAPER_RULE_VERSION,
        "eligibility_verified": eligibility_verified,
        "venue": VENUE_NAME,
        "signal_oracle": SIGNAL_ORACLE_NAME,
        "vol_scale": round(latest_vol_scale, 6),
        "btc_hedge_weight": round(latest_hedge_w, 6),
        "gross_leverage": round(gross_lev, 6),
        "net_exposure": round(net_exp, 6),
        "n_tradable_coins": len(rankings_rows),
        "n_tranche_rolloffs": sum(1 for r in rankings_rows if r["tranche_rolloff"]),
        "positions": positions_log,
        "prices_at_utc": prices_at_utc,
        "hl_marks": hl_marks,
    }
    paper_logged = _append_paper_log(paper_log_path, paper_entry)

    return {
        "as_of_utc": as_of_utc,
        "trial_name": trial_name,
        "rule_version": PAPER_RULE_VERSION,
        "eligibility_verified": eligibility_verified,
        "n_tradable_coins": len(rankings_rows),
        "n_tranche_rolloffs": paper_entry["n_tranche_rolloffs"],
        "n_exported_symbols": len(active_exported_syms),
        "removed_stale_files": removed_files,
        "vol_scale": latest_vol_scale,
        "btc_hedge_weight": latest_hedge_w,
        "gross_leverage": gross_lev,
        "net_exposure": net_exp,
        "rankings": rankings_rows,
        "paper_log_path": str(paper_log_path),
        "paper_logged": paper_logged,
    }


def _print_summary(summary: dict[str, Any]) -> None:
    elig_tag = "verified" if summary.get("eligibility_verified") else "UNVERIFIED"
    print(
        f"\n=== Hyperliquid Live Carry Book ({summary['trial_name']}, {summary.get('rule_version', '')}) ===\n"
        f"As-Of UTC:      {summary['as_of_utc']} | Eligibility: {elig_tag}\n"
        f"Tradable Coins: {summary['n_tradable_coins']} (rolloffs={summary.get('n_tranche_rolloffs', 0)}) | "
        f"Exported Files: {summary['n_exported_symbols']} | Stale Removed: {len(summary['removed_stale_files'])}\n"
        f"Vol Scale:      {summary['vol_scale']:.3f}x | BTC Hedge: {summary['btc_hedge_weight']:+.4f} | "
        f"Gross Lev: {summary['gross_leverage']:.3f} | Net Exp: {summary['net_exposure']:+.4f}\n"
        f"Paper Log:      {summary['paper_log_path']}"
    )
    active_rows = [r for r in summary["rankings"] if r["action"] != 0]
    longs = [r for r in active_rows if r["side"] == "LONG"]
    hedges = [r for r in active_rows if r["side"] == "HEDGE"]
    shorts = sorted([r for r in active_rows if r["side"] == "SHORT"], key=lambda r: r["target_weight"])

    print(f"\n{'Side':<6} {'Symbol':<10} {'Weight':>9} {'Score':>9} {'HL 30d($M)':>10} {'HL 24h($M)':>10} {'Flags'}")
    print("-" * 78)
    for r in longs + hedges + shorts:
        sc = f"{r['score']:+9.4f}" if r["score"] is not None else f"{'null':>9}"
        adv30 = f"{r['hl_qvol_30d']/1e6:10.2f}" if r.get("hl_qvol_30d") is not None else f"{'n/a':>10}"
        v24 = f"{r['hl_day_ntl_vlm']/1e6:10.2f}" if r.get("hl_day_ntl_vlm") is not None else f"{'n/a':>10}"
        flags = []
        if r.get("tranche_rolloff"):
            flags.append("[ROLLOFF]")
        if r.get("low_24h_vol_warning"):
            flags.append("[WARN:24h<$1M]")
        print(f"{r['side']:<6} {r['symbol']:<10} {r['target_weight']:+9.4f} {sc} {adv30} {v24} {' '.join(flags)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build daily Cross-Venue Oracle Carry Book for Hyperliquid.")
    parser.add_argument("--trial", default=DEFAULT_TRIAL, help="Frozen CryptoCarryV3 trial name.")
    parser.add_argument("--as-of", default=None, help="Optional YYYY-MM-DD UTC truncation date.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Dashboard signals export directory.")
    parser.add_argument("--paper-log", type=Path, default=DEFAULT_PAPER_LOG, help="JSONL forward paper-log path.")
    parser.add_argument("--panel-path", type=Path, default=V1_PANEL_PATH, help="Base Binance 1d panel Parquet path.")
    parser.add_argument("--delta-cache", type=Path, default=DEFAULT_DELTA_CACHE, help="Incremental delta Parquet path.")
    parser.add_argument("--hl-candles-path", type=Path, default=None, help="Optional Hyperliquid daily candles Parquet path (for --offline).")
    parser.add_argument("--hl-candle-cache", type=Path, default=DEFAULT_HL_CANDLE_CACHE, help="Incremental Hyperliquid 1d candle cache path.")
    parser.add_argument("--allow-unverified-offline", action="store_true", help="Allow --offline run without HL daily candles (marks eligibility_verified=false).")
    parser.add_argument("--export-bars", type=int, default=365, help="Trailing daily bars written per symbol.")
    parser.add_argument("--no-clean-stale", action="store_true", help="Keep stale *-usd_signals.json files.")
    parser.add_argument("--offline", action="store_true", help="Skip all HTTP calls; use local panel & optional --hl-meta-path / --hl-candles-path.")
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

    hl_candles_df: pd.DataFrame | None = None
    prices_at_utc: str | None = None  # offline runs have no live price time, so are never scored
    if args.offline:
        panel = base_panel
        if args.delta_cache.exists():
            delta_df = pd.read_parquet(args.delta_cache)
            if not delta_df.empty:
                delta_df["timestamp"] = pd.to_datetime(delta_df["timestamp"], utc=True)
                panel = pd.concat([base_panel, delta_df], ignore_index=True)
        if args.hl_meta_path is not None:
            raw_meta = json.loads(args.hl_meta_path.read_text(encoding="utf-8"))
            hl_active = parse_hyperliquid_meta_and_ctxs(raw_meta)
        else:
            hl_active = {str(s): {"hl_coin": str(s).replace("-USD", "")} for s in panel["symbol"].unique()}
        if args.hl_candles_path is not None:
            hl_candles_df = load_seed_hl_candles(seed_path=args.hl_candles_path, cache_path=None)
        elif args.hl_candle_cache.exists() or HL_PANEL_PATH.exists():
            hl_candles_df = load_seed_hl_candles(seed_path=HL_PANEL_PATH, cache_path=args.hl_candle_cache)
    else:
        # Fetched first: the Binance coverage check needs to know which coins are tradable.
        hl_active = fetch_hyperliquid_active_universe()
        delta_df = update_binance_delta_cache(
            base_panel,
            delta_cache_path=args.delta_cache,
            as_of=args.as_of,
            required_symbols=set(hl_active),
        )
        panel = (
            pd.concat([base_panel, delta_df], ignore_index=True)
            if not delta_df.empty
            else base_panel
        )
        base_syms = set(panel["symbol"].astype(str).unique())
        overlap_coins = sorted(
            {meta["hl_coin"] for sym, meta in hl_active.items() if sym in base_syms or sym == HEDGE_SYMBOL}
        )
        hl_candles_df = update_hl_candles_cache(
            overlap_coins,
            seed_path=HL_PANEL_PATH,
            cache_path=args.hl_candle_cache,
            as_of=args.as_of,
        )
        # Fetched again now that all signal data is in: the paper test must not enter at prices
        # from before the signal could be computed, however long the downloads took.
        hl_active = fetch_hyperliquid_active_universe()
        prices_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    summary = generate_live_snapshot(
        panel_df=panel,
        hl_active=hl_active,
        hl_candles_df=hl_candles_df,
        allow_unverified_offline=args.allow_unverified_offline,
        out_dir=args.out_dir,
        paper_log_path=args.paper_log,
        trial_name=args.trial,
        prices_at_utc=prices_at_utc,
        export_bars=args.export_bars,
        as_of=args.as_of,
        clean_stale=not args.no_clean_stale,
    )
    _print_summary(summary)


if __name__ == "__main__":
    main()
