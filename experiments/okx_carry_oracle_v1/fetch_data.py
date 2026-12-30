"""Keyless historical downloader for OKX USDT-SWAP daily signal panel.

Fetches strictly UTC-midnight (`bar=1Dutc`) candles, mark price candles, spot index
candles, and realized funding settlements for `UNIVERSE_56` mapped to `{BASE}-USDT-SWAP`.

Key OKX API details handled explicitly:
  - Always passes `bar="1Dutc"` (never `bar="1D"`, which closes at UTC+8 / 16:00 UTC).
  - Keeps only completed bars where `confirm == "1"`.
  - Handles HTTP 429/5xx and OKX JSON `"code" == "50011"` with exponential backoff;
    `"51001"` (unlisted swap/family) skips cleanly; all other non-`"0"` codes raise.
  - Historical funding cascades:
      1. `market-data-history?module=3&instType=SWAP&dateAggrType=monthly` (6-month chunks)
      2. `priapi/v5/broker/public/orderRecord` (`cdn/okex/traderecords/swaprate/monthly/{YYYYMM}`,
         cached once per month across all symbols)
      3. `market-data-history?module=3&instType=SWAP&dateAggrType=daily`
      4. `public/funding-rate-history` for recent <=90d windows
  - Holdout vault strictly locked (`>= 2025-11-01`): refuses `--end >= 2025-11-01` unless
    `--allow-holdout-download` is explicitly passed.

Usage:
    python -m experiments.okx_carry_oracle_v1.fetch_data --probe
    python -m experiments.okx_carry_oracle_v1.fetch_data
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import os
import re
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from experiments.crypto_carry_v1.fetch_data import UNIVERSE_56, binance_to_dashboard_symbol
from src.research.display import _safe_box
from src.research.progress import sweep_progress

BASE_URL = "https://www.okx.com"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "artifacts"
HOLDOUT_START = "2025-11-01"
DEFAULT_START = "2023-03-01"
DEFAULT_END = "2025-10-31"
# Always UTC midnight; OKX "1D" closes at UTC+8 (16:00 UTC) and leaks/shifts daily bars.
OKX_BAR = "1Dutc"
OKX_CODE_OK = "0"
OKX_CODE_RATE_LIMIT = "50011"
OKX_CODE_NOT_FOUND = "51001"
FUNDING_HIST_MAX_DAYS = 90

HL_PANEL_PATH = (
    Path(__file__).resolve().parents[1] / "hyperliquid_carry_v1" / "artifacts" / "panel_1d.parquet"
)
BN_PANEL_PATH = (
    Path(__file__).resolve().parents[1] / "crypto_carry_v1" / "artifacts" / "panel_1d.parquet"
)


def binance_to_okx_inst_id(raw_symbol: str) -> str:
    """Convert Binance USD-M symbol (BTCUSDT) to OKX swap instId (BTC-USDT-SWAP)."""
    clean = raw_symbol.strip().upper()
    if clean.endswith("USDT"):
        return f"{clean[:-4]}-USDT-SWAP"
    return f"{clean}-SWAP"


def binance_to_okx_family(raw_symbol: str) -> str:
    """Convert Binance USD-M symbol (BTCUSDT) to OKX swap family / index (BTC-USDT)."""
    clean = raw_symbol.strip().upper()
    if clean.endswith("USDT"):
        return f"{clean[:-4]}-USDT"
    return clean


def validate_date_window(
    start: str,
    end: str,
    *,
    allow_holdout_download: bool = False,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Validate requested [start, end] UTC dates and enforce the locked holdout boundary."""
    start_ts = pd.Timestamp(start, tz="UTC").floor("D")
    end_ts = pd.Timestamp(end, tz="UTC").floor("D")
    if end_ts < start_ts:
        raise ValueError(f"end date {end!r} must be >= start date {start!r}")
    holdout_ts = pd.Timestamp(HOLDOUT_START, tz="UTC")
    if end_ts >= holdout_ts and not allow_holdout_download:
        raise ValueError(
            f"Refusing to download rows >= {HOLDOUT_START} (requested --end {end}). "
            "Pass --allow-holdout-download only when explicitly unlocking holdout data."
        )
    return start_ts, end_ts


class _RateLimiter:
    """Thread-safe minimum-interval rate limiter for shared OKX HTTP calls."""

    def __init__(self, rps: float = 8.0) -> None:
        if rps <= 0.0:
            raise ValueError(f"rps must be > 0, got {rps}")
        self._min_interval = 1.0 / rps
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                wait_s = self._next_allowed - now
                if wait_s <= 0.0:
                    self._next_allowed = now + self._min_interval
                    return
            time.sleep(wait_s)


def _retry_after_seconds(resp: httpx.Response, default_s: float) -> float:
    raw = resp.headers.get("Retry-After")
    if raw:
        try:
            return max(float(raw), 0.1)
        except ValueError:
            pass
    return default_s


def okx_get_json(
    client: httpx.Client,
    url: str,
    params: dict[str, Any] | None = None,
    *,
    limiter: _RateLimiter | None = None,
    max_retries: int = 5,
    base_delay_s: float = 0.5,
) -> dict[str, Any] | None:
    """Issue a rate-limited OKX GET returning JSON payload, or None on 51001 unlisted swap.

    Retries HTTP 429/5xx, transport errors, and OKX JSON `"code" == "50011"` with exponential
    backoff. Raises RuntimeError on any other non-`"0"` OKX code so silent API failures abort.
    """
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        if limiter is not None:
            limiter.wait()
        delay = min(base_delay_s * (2 ** attempt), 16.0)
        try:
            resp = client.get(url, params=params)
        except httpx.HTTPError as exc:
            last_exc = exc
            if attempt >= max_retries:
                raise RuntimeError(f"OKX HTTP error after {max_retries + 1} attempts for {url}: {exc}") from exc
            time.sleep(delay)
            continue

        if resp.status_code == 429 or 500 <= resp.status_code < 600:
            if attempt >= max_retries:
                raise RuntimeError(
                    f"OKX HTTP {resp.status_code} after {max_retries + 1} attempts for {url}"
                )
            time.sleep(_retry_after_seconds(resp, delay))
            continue

        if resp.status_code >= 400:
            raise RuntimeError(f"OKX HTTP {resp.status_code} for {url}: {resp.text[:200]}")

        try:
            payload = resp.json()
        except ValueError as exc:
            if attempt >= max_retries:
                raise RuntimeError(
                    f"OKX invalid JSON (HTTP {resp.status_code}) for {url}: {resp.text[:200]}"
                ) from exc
            time.sleep(delay)
            continue
        if not isinstance(payload, dict):
            raise RuntimeError(
                f"OKX unexpected JSON payload type {type(payload).__name__} for {url}"
            )
        code = str(payload.get("code", ""))
        if code == OKX_CODE_OK:
            return payload
        if code == OKX_CODE_NOT_FOUND:
            return None
        if code == OKX_CODE_RATE_LIMIT:
            if attempt >= max_retries:
                raise RuntimeError(
                    f"OKX rate limit (50011) persisted after {max_retries + 1} attempts for {url}"
                )
            time.sleep(delay)
            continue
        msg = str(payload.get("msg", ""))
        raise RuntimeError(f"OKX API error code={code} msg={msg!r} for {url}")

    if last_exc is not None:
        raise last_exc
    return None


def _download_bytes(
    client: httpx.Client,
    url: str,
    *,
    limiter: _RateLimiter | None = None,
    max_retries: int = 4,
    base_delay_s: float = 0.5,
) -> bytes | None:
    """Download binary archive bytes with retry on 429/5xx; returns None on 404."""
    for attempt in range(max_retries + 1):
        if limiter is not None:
            limiter.wait()
        delay = min(base_delay_s * (2 ** attempt), 16.0)
        try:
            resp = client.get(url)
        except httpx.HTTPError:
            if attempt >= max_retries:
                return None
            time.sleep(delay)
            continue
        if resp.status_code == 404:
            return None
        if resp.status_code == 429 or 500 <= resp.status_code < 600:
            if attempt >= max_retries:
                return None
            time.sleep(_retry_after_seconds(resp, delay))
            continue
        if resp.status_code >= 400:
            return None
        return resp.content
    return None


def parse_okx_candles(raw_rows: list[list[Any]]) -> pd.DataFrame:
    """Parse OKX `history-candles` rows (`bar=1Dutc`), keeping completed bars with quote_vol > 0.

    Expected row layout: `[ts, open, high, low, close, vol, volCcy, volCcyQuote, confirm]`.
    """
    cols = ["timestamp", "open", "high", "low", "close", "volume", "quote_volume"]
    if not raw_rows:
        return pd.DataFrame(columns=cols)

    records: list[dict[str, Any]] = []
    for row in raw_rows:
        if len(row) < 9:
            continue
        # Drop live / unconfirmed bars so daily closes are strictly final.
        if str(row[8]) != "1":
            continue
        try:
            ts_ms = int(row[0])
            o = float(row[1])
            h = float(row[2])
            lo = float(row[3])
            c = float(row[4])
            vol_base = float(row[6])
            qvol = float(row[7])
        except (TypeError, ValueError):
            continue
        if not (np.isfinite(c) and c > 0.0 and np.isfinite(qvol) and qvol > 0.0):
            continue
        records.append(
            {
                "timestamp": pd.Timestamp(ts_ms, unit="ms", tz="UTC").floor("D"),
                "open": o,
                "high": h,
                "low": lo,
                "close": c,
                "volume": vol_base,
                "quote_volume": qvol,
            }
        )

    if not records:
        return pd.DataFrame(columns=cols)
    return (
        pd.DataFrame(records, columns=cols)
        .drop_duplicates(subset=["timestamp"], keep="last")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )


def parse_okx_price_candles(raw_rows: list[list[Any]], value_col: str) -> pd.DataFrame:
    """Parse OKX mark/index candle rows (`[ts, open, high, low, close, confirm]`)."""
    cols = ["timestamp", value_col]
    if not raw_rows:
        return pd.DataFrame(columns=cols)

    records: list[dict[str, Any]] = []
    for row in raw_rows:
        if len(row) < 6:
            continue
        if str(row[5]) != "1":
            continue
        try:
            ts_ms = int(row[0])
            close_val = float(row[4])
        except (TypeError, ValueError):
            continue
        if not (np.isfinite(close_val) and close_val > 0.0):
            continue
        records.append(
            {
                "timestamp": pd.Timestamp(ts_ms, unit="ms", tz="UTC").floor("D"),
                value_col: close_val,
            }
        )

    if not records:
        return pd.DataFrame(columns=cols)
    return (
        pd.DataFrame(records, columns=cols)
        .drop_duplicates(subset=["timestamp"], keep="last")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )


def _norm_header(name: str) -> str:
    clean = str(name).lstrip("\ufeff").strip().lower()
    return re.sub(r"[^a-z0-9]+", "", clean)


def _parse_mixed_utc_timestamps(series: pd.Series) -> pd.Series:
    """Parse epoch (s/ms/us/ns) or ISO-8601 strings into tz-aware UTC timestamps."""
    out = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns, UTC]")
    num = pd.to_numeric(series, errors="coerce")
    num_mask = num.notna() & np.isfinite(num)
    if num_mask.any():
        vals = num.loc[num_mask].abs()
        ns_mask = vals >= 1e17
        us_mask = (vals >= 1e14) & ~ns_mask
        ms_mask = (vals >= 1e11) & ~ns_mask & ~us_mask
        s_mask = ~ns_mask & ~us_mask & ~ms_mask
        for mask, unit in ((ns_mask, "ns"), (us_mask, "us"), (ms_mask, "ms"), (s_mask, "s")):
            idx = vals.index[mask]
            if len(idx):
                out.loc[idx] = pd.to_datetime(num.loc[idx].astype("int64"), unit=unit, utc=True)

    str_mask = ~num_mask & series.notna()
    if str_mask.any():
        out.loc[str_mask] = pd.to_datetime(series.loc[str_mask].astype(str), utc=True, errors="coerce")
    return out


def _extract_funding_settlements_df(
    raw_bytes: bytes,
    *,
    inst_id: str | None = None,
) -> pd.DataFrame:
    """Extract normalized `(dt_hr, rate)` settlement rows from ZIP or plain CSV bytes."""
    empty = pd.DataFrame(columns=["dt_hr", "rate"])
    if not raw_bytes:
        return empty

    csv_frames: list[pd.DataFrame] = []
    try:
        if zipfile.is_zipfile(io.BytesIO(raw_bytes)):
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                for member in zf.namelist():
                    if member.endswith("/") or member.startswith("__MACOSX"):
                        continue
                    if member.lower().endswith(".csv") or len(zf.namelist()) == 1:
                        text = zf.read(member).decode("utf-8", errors="replace")
                        if text.strip():
                            csv_frames.append(pd.read_csv(io.StringIO(text)))
        else:
            text = raw_bytes.decode("utf-8", errors="replace")
            if text.strip():
                csv_frames.append(pd.read_csv(io.StringIO(text)))
    except (zipfile.BadZipFile, pd.errors.ParserError, UnicodeDecodeError):
        return empty

    if not csv_frames:
        return empty

    out_parts: list[pd.DataFrame] = []
    target_inst = inst_id.strip().upper() if inst_id else None
    target_family = (
        target_inst[:-5] if target_inst and target_inst.endswith("-SWAP") else target_inst
    )

    for df in csv_frames:
        if df.empty:
            continue
        col_map = {_norm_header(c): c for c in df.columns}

        # Filter multi-instrument archive bundles (e.g. priapi monthly swaprate files).
        if target_inst is not None:
            inst_col = next(
                (
                    col_map[k]
                    for k in ("instid", "instrumentname", "instname", "symbol")
                    if k in col_map
                ),
                None,
            )
            fam_col = col_map.get("instfamily")
            if inst_col is not None:
                vals = df[inst_col].astype(str).str.strip().str.upper()
                df = df.loc[vals.isin({target_inst, target_family})]
            elif fam_col is not None and target_family is not None:
                vals = df[fam_col].astype(str).str.strip().str.upper()
                df = df.loc[vals == target_family]
            if df.empty:
                continue

        ts_col = next(
            (
                col_map[k]
                for k in ("fundingtime", "calctime", "timestamp", "ts", "time")
                if k in col_map
            ),
            None,
        )
        if ts_col is None:
            continue

        # Always prefer realized funding over predicted/indicative funding per row.
        realized_col = next(
            (col_map[k] for k in ("realizedrate", "actualrate") if k in col_map),
            None,
        )
        fallback_col = next(
            (col_map[k] for k in ("fundingrate", "lastfundingrate", "rate") if k in col_map),
            None,
        )
        if realized_col is None and fallback_col is None:
            continue

        rate = (
            pd.to_numeric(df[realized_col], errors="coerce")
            if realized_col is not None
            else pd.Series(np.nan, index=df.index, dtype=np.float64)
        )
        if fallback_col is not None:
            rate = rate.combine_first(pd.to_numeric(df[fallback_col], errors="coerce"))

        dt = _parse_mixed_utc_timestamps(df[ts_col])
        part = pd.DataFrame({"dt": dt, "rate": rate}).dropna(subset=["dt", "rate"])
        if part.empty:
            continue
        # Round +ms settlement jitter (e.g. 00:00:00.004Z) to the nearest hour boundary.
        part["dt_hr"] = part["dt"].dt.round("1h")
        out_parts.append(part[["dt_hr", "rate"]])

    if not out_parts:
        return empty
    return pd.concat(out_parts, ignore_index=True).drop_duplicates(subset=["dt_hr"], keep="last")


def aggregate_funding_settlements(settlements: pd.DataFrame) -> pd.DataFrame:
    """Aggregate normalized `(dt_hr, rate)` settlements into causal & forward daily funding.

    Exact boundaries after rounding +ms jitter to the nearest hour:
      - causal `funding_1d(D)`: settlements inside `[D 00:00, D 23:59]` UTC
      - post-entry `fwd_funding_1d(D)`: settlements inside `(D+1 00:00, D+2 00:00]` UTC
    Missing days stay absent (`NaN` after left-joining onto candles) - never zero-filled.
    """
    cols = ["timestamp", "funding_1d", "fwd_funding_1d"]
    if settlements.empty:
        return pd.DataFrame(columns=cols)

    df = settlements.dropna(subset=["dt_hr", "rate"]).copy()
    df["dt_hr"] = pd.to_datetime(df["dt_hr"], utc=True).dt.round("1h")
    df["rate"] = pd.to_numeric(df["rate"], errors="coerce")
    df = df.dropna(subset=["dt_hr", "rate"]).drop_duplicates(subset=["dt_hr"], keep="last")
    if df.empty:
        return pd.DataFrame(columns=cols)

    causal_day = df["dt_hr"].dt.floor("D")
    causal = df.groupby(causal_day)["rate"].sum().rename("funding_1d")

    # Subtract 1s before flooring so exact D+1 00:00 maps to entry day D-1 (already settled
    # right at bar D close), while D+1 01:00..D+2 00:00 map to entry day D.
    entry_day = (df["dt_hr"] - pd.Timedelta(seconds=1)).dt.floor("D") - pd.Timedelta(days=1)
    fwd = df.groupby(entry_day)["rate"].sum().rename("fwd_funding_1d")

    out = pd.concat([causal, fwd], axis=1).sort_index()
    out.index.name = "timestamp"
    out = out.reset_index()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    return out[cols].sort_values("timestamp").reset_index(drop=True)


def parse_okx_funding_csv_bytes(
    raw_bytes: bytes,
    *,
    inst_id: str | None = None,
) -> pd.DataFrame:
    """Parse OKX funding CSV/ZIP bytes into causal `funding_1d` and `fwd_funding_1d`."""
    settlements = _extract_funding_settlements_df(raw_bytes, inst_id=inst_id)
    return aggregate_funding_settlements(settlements)


def _extract_archive_urls(payload: Any) -> list[str]:
    """Recursively extract downloadable archive URLs from OKX history/orderRecord JSON."""
    urls: list[str] = []
    if isinstance(payload, dict):
        for k, v in payload.items():
            if isinstance(v, str) and v.startswith(("http://", "https://")):
                if k.lower() in {"url", "downloadurl", "href"} or ".zip" in v.lower() or ".csv" in v.lower():
                    urls.append(v)
            else:
                urls.extend(_extract_archive_urls(v))
    elif isinstance(payload, list):
        for item in payload:
            urls.extend(_extract_archive_urls(item))
    return list(dict.fromkeys(urls))


def _chunk_date_windows(
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    months_per_chunk: int = 6,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Split [start_ts, end_ts] into contiguous <=6-month UTC chunks."""
    windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    cur = start_ts.floor("D")
    end_day = end_ts.floor("D")
    while cur <= end_day:
        nxt_end = min(
            cur + pd.DateOffset(months=months_per_chunk) - pd.Timedelta(days=1),
            end_day,
        )
        windows.append((cur, nxt_end))
        cur = nxt_end + pd.Timedelta(days=1)
    return windows


def _fetch_paginated_candles(
    client: httpx.Client,
    endpoint: str,
    inst_id: str,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    *,
    limiter: _RateLimiter,
    limit: int = 100,
) -> list[list[Any]]:
    """Paginate backward through OKX `history-*candles` using `after` cursor (exclusive)."""
    start_ms = int(start_ts.timestamp() * 1000)
    # Use end_ts + 1h (exclusive) so the final 1Dutc bar (opening at end_ts 00:00Z) is returned
    # without fetching end_ts + 1d (which could cross the locked holdout boundary).
    after_ms: int | None = int((end_ts + pd.Timedelta(hours=1)).timestamp() * 1000)
    rows_by_ts: dict[str, list[Any]] = {}

    for _ in range(100):
        params: dict[str, Any] = {"instId": inst_id, "bar": OKX_BAR, "limit": str(limit)}
        if after_ms is not None:
            params["after"] = str(after_ms)
        payload = okx_get_json(client, f"{BASE_URL}{endpoint}", params=params, limiter=limiter)
        if payload is None:
            break
        batch = payload.get("data") or []
        if not batch:
            break

        oldest_ms: int | None = None
        for row in batch:
            if not row:
                continue
            ts_str = str(row[0])
            try:
                ts_ms = int(ts_str)
            except ValueError:
                continue
            rows_by_ts[ts_str] = row
            if oldest_ms is None or ts_ms < oldest_ms:
                oldest_ms = ts_ms

        if oldest_ms is None or oldest_ms <= start_ms or len(batch) < limit:
            break
        if after_ms is not None and oldest_ms >= after_ms:
            break
        after_ms = oldest_ms

    return list(rows_by_ts.values())


def _fetch_funding_history_api(
    client: httpx.Client,
    inst_id: str,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    *,
    limiter: _RateLimiter,
    allow_holdout_download: bool = False,
) -> pd.DataFrame:
    """Fetch recent (<=90d) funding settlements via `/api/v5/public/funding-rate-history`."""
    start_ms = int(start_ts.timestamp() * 1000)
    raw_end = end_ts + pd.Timedelta(days=1)
    if not allow_holdout_download:
        raw_end = min(raw_end, pd.Timestamp(HOLDOUT_START, tz="UTC"))
    end_ms = int(raw_end.timestamp() * 1000) - 1
    after_ms: int | None = end_ms + 1
    records: list[dict[str, Any]] = []

    for _ in range(20):
        params: dict[str, Any] = {"instId": inst_id, "limit": "100"}
        if after_ms is not None:
            params["after"] = str(after_ms)
        payload = okx_get_json(
            client,
            f"{BASE_URL}/api/v5/public/funding-rate-history",
            params=params,
            limiter=limiter,
        )
        if payload is None:
            break
        batch = payload.get("data") or []
        if not batch:
            break

        oldest_ms: int | None = None
        for item in batch:
            try:
                ts_ms = int(item["fundingTime"])
            except (KeyError, TypeError, ValueError):
                continue
            if oldest_ms is None or ts_ms < oldest_ms:
                oldest_ms = ts_ms
            # Prefer realizedRate over fundingRate.
            raw_rate = item.get("realizedRate")
            if raw_rate in (None, ""):
                raw_rate = item.get("fundingRate")
            try:
                rate = float(raw_rate)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(rate):
                continue
            if start_ms <= ts_ms <= end_ms:
                records.append(
                    {
                        "dt_hr": pd.Timestamp(ts_ms, unit="ms", tz="UTC").round("1h"),
                        "rate": rate,
                    }
                )

        if oldest_ms is None or oldest_ms <= start_ms or len(batch) < 100:
            break
        if after_ms is not None and oldest_ms >= after_ms:
            break
        after_ms = oldest_ms

    if not records:
        return pd.DataFrame(columns=["dt_hr", "rate"])
    return pd.DataFrame(records).drop_duplicates(subset=["dt_hr"], keep="last")


def _fetch_market_data_history_funding(
    client: httpx.Client,
    inst_family: str,
    inst_id: str,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    *,
    date_aggr_type: str,
    limiter: _RateLimiter,
) -> pd.DataFrame:
    """Download OKX `market-data-history?module=3` funding archives in 6-month chunks."""
    parts: list[pd.DataFrame] = []
    for win_start, win_end in _chunk_date_windows(start_ts, end_ts, months_per_chunk=6):
        params = {
            "module": "3",
            "instType": "SWAP",
            "instFamilyList": inst_family,
            "dateAggrType": date_aggr_type,
            "begin": str(int(win_start.timestamp() * 1000)),
            "end": str(int((win_end + pd.Timedelta(days=1)).timestamp() * 1000 - 1)),
        }
        payload = okx_get_json(
            client,
            f"{BASE_URL}/api/v5/public/market-data-history",
            params=params,
            limiter=limiter,
        )
        if payload is None:
            continue
        for url in _extract_archive_urls(payload):
            raw = _download_bytes(client, url, limiter=limiter)
            if raw is None:
                continue
            part = _extract_funding_settlements_df(raw, inst_id=inst_id)
            if not part.empty:
                parts.append(part)
    if not parts:
        return pd.DataFrame(columns=["dt_hr", "rate"])
    return pd.concat(parts, ignore_index=True).drop_duplicates(subset=["dt_hr"], keep="last")


class _MonthlyOrderRecordCache:
    """Thread-safe cache for `priapi/v5/broker/public/orderRecord` monthly swaprate bundles."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._month_locks: dict[str, threading.Lock] = {}
        self._blobs: dict[str, list[bytes]] = {}

    def _get_month_lock(self, ym: str) -> threading.Lock:
        with self._lock:
            lock = self._month_locks.get(ym)
            if lock is None:
                lock = threading.Lock()
                self._month_locks[ym] = lock
            return lock

    def get_month_blobs(
        self,
        client: httpx.Client,
        ym: str,
        *,
        limiter: _RateLimiter,
    ) -> list[bytes]:
        # Fast path under brief global lock; HTTP I/O happens under the per-month lock only.
        with self._lock:
            cached = self._blobs.get(ym)
        if cached is not None:
            return cached

        month_lock = self._get_month_lock(ym)
        with month_lock:
            with self._lock:
                cached = self._blobs.get(ym)
            if cached is not None:
                return cached
            blobs = self._download_month_blobs(client, ym, limiter=limiter)
            # Only cache successful downloads so transient outages do not poison the month.
            if blobs is not None:
                with self._lock:
                    self._blobs[ym] = blobs
                return blobs
            return []

    @staticmethod
    def _download_month_blobs(
        client: httpx.Client,
        ym: str,
        *,
        limiter: _RateLimiter,
        max_retries: int = 3,
        base_delay_s: float = 0.5,
    ) -> list[bytes] | None:
        path = f"cdn/okex/traderecords/swaprate/monthly/{ym}"
        params = {"t": str(int(time.time() * 1000)), "path": path}
        resp: httpx.Response | None = None
        for attempt in range(max_retries + 1):
            limiter.wait()
            delay = min(base_delay_s * (2 ** attempt), 8.0)
            try:
                resp = client.get(f"{BASE_URL}/priapi/v5/broker/public/orderRecord", params=params)
            except httpx.HTTPError:
                if attempt >= max_retries:
                    return None
                time.sleep(delay)
                continue
            if resp.status_code == 429 or 500 <= resp.status_code < 600:
                if attempt >= max_retries:
                    return None
                time.sleep(_retry_after_seconds(resp, delay))
                continue
            if resp.status_code != 200:
                return None
            break
        if resp is None:
            return None
        ctype = resp.headers.get("content-type", "").lower()
        if "json" not in ctype:
            return [resp.content] if resp.content else []
        try:
            payload = resp.json()
        except ValueError:
            return None
        if not isinstance(payload, dict):
            return None
        urls = _extract_archive_urls(payload)
        blobs: list[bytes] = []
        for url in urls:
            raw = _download_bytes(client, url, limiter=limiter)
            if raw:
                blobs.append(raw)
        return blobs


def _months_in_window(start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> list[str]:
    periods = pd.period_range(
        start=start_ts.strftime("%Y-%m"),
        end=end_ts.strftime("%Y-%m"),
        freq="M",
    )
    return [p.strftime("%Y%m") for p in periods]


def _fetch_order_record_funding(
    client: httpx.Client,
    inst_id: str,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    *,
    cache: _MonthlyOrderRecordCache,
    limiter: _RateLimiter,
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    # Include the following month when still inside download window so D+2 00:00 maps cleanly.
    for ym in _months_in_window(start_ts, end_ts):
        for blob in cache.get_month_blobs(client, ym, limiter=limiter):
            part = _extract_funding_settlements_df(blob, inst_id=inst_id)
            if not part.empty:
                parts.append(part)
    if not parts:
        return pd.DataFrame(columns=["dt_hr", "rate"])
    return pd.concat(parts, ignore_index=True).drop_duplicates(subset=["dt_hr"], keep="last")


def _missing_funding_days(
    expected_days: set[pd.Timestamp],
    settlement_parts: list[pd.DataFrame],
) -> list[pd.Timestamp]:
    if not settlement_parts:
        return sorted(expected_days)
    covered: set[pd.Timestamp] = set()
    for part in settlement_parts:
        if not part.empty:
            covered.update(pd.to_datetime(part["dt_hr"], utc=True).dt.floor("D"))
    return sorted(expected_days - covered)


def fetch_symbol(
    raw_symbol: str,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    *,
    limiter: _RateLimiter,
    order_record_cache: _MonthlyOrderRecordCache,
    timeout_s: float = 20.0,
    allow_holdout_download: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch candles, mark/index basis, and realized funding for one `UNIVERSE_56` symbol."""
    inst_id = binance_to_okx_inst_id(raw_symbol)
    inst_family = binance_to_okx_family(raw_symbol)
    dash_symbol = binance_to_dashboard_symbol(raw_symbol)

    with httpx.Client(
        timeout=timeout_s,
        headers={"User-Agent": "rl-stocks-research/1.0"},
        follow_redirects=True,
    ) as client:
        raw_candles = _fetch_paginated_candles(
            client,
            "/api/v5/market/history-candles",
            inst_id,
            start_ts,
            end_ts,
            limiter=limiter,
        )
        candles_df = parse_okx_candles(raw_candles)
        candles_df = candles_df.loc[
            (candles_df["timestamp"] >= start_ts) & (candles_df["timestamp"] <= end_ts)
        ].copy()
        if candles_df.empty:
            return pd.DataFrame(), {
                "raw_symbol": raw_symbol,
                "inst_id": inst_id,
                "symbol": dash_symbol,
                "rows": 0,
                "status": "skipped_unlisted_or_empty",
                "funding_source": "none",
            }

        raw_mark = _fetch_paginated_candles(
            client,
            "/api/v5/market/history-mark-price-candles",
            inst_id,
            start_ts,
            end_ts,
            limiter=limiter,
        )
        mark_df = parse_okx_price_candles(raw_mark, "mark_close")
        mark_df = mark_df.loc[(mark_df["timestamp"] >= start_ts) & (mark_df["timestamp"] <= end_ts)].copy()

        raw_index = _fetch_paginated_candles(
            client,
            "/api/v5/market/history-index-candles",
            inst_family,
            start_ts,
            end_ts,
            limiter=limiter,
        )
        index_df = parse_okx_price_candles(raw_index, "index_close")
        index_df = index_df.loc[(index_df["timestamp"] >= start_ts) & (index_df["timestamp"] <= end_ts)].copy()

        # Historical funding fallback cascade; realized tiers (1-3) take precedence over Tier 4.
        expected_days = set(candles_df["timestamp"])
        settlement_parts: list[pd.DataFrame] = []
        sources_used: list[str] = []

        # 1. Primary: market-data-history monthly archives.
        mdh_monthly = _fetch_market_data_history_funding(
            client,
            inst_family,
            inst_id,
            start_ts,
            end_ts,
            date_aggr_type="monthly",
            limiter=limiter,
        )
        if not mdh_monthly.empty:
            settlement_parts.append(mdh_monthly)
            sources_used.append("mdh_monthly")

        # 2. Fallback: priapi monthly swaprate archive for any still-missing days.
        missing = _missing_funding_days(expected_days, settlement_parts)
        if missing:
            or_df = _fetch_order_record_funding(
                client,
                inst_id,
                missing[0],
                missing[-1],
                cache=order_record_cache,
                limiter=limiter,
            )
            if not or_df.empty:
                settlement_parts.append(or_df)
                sources_used.append("order_record")

        # 3. Fallback: market-data-history daily archives for any still-missing days.
        missing = _missing_funding_days(expected_days, settlement_parts)
        if missing:
            mdh_daily = _fetch_market_data_history_funding(
                client,
                inst_family,
                inst_id,
                missing[0],
                missing[-1],
                date_aggr_type="daily",
                limiter=limiter,
            )
            if not mdh_daily.empty:
                settlement_parts.append(mdh_daily)
                sources_used.append("mdh_daily")

        # 4. Recent tail fallback (<=90d from now) via public/funding-rate-history.
        recent_cutoff = pd.Timestamp.now(tz="UTC").floor("D") - pd.Timedelta(days=FUNDING_HIST_MAX_DAYS)
        if end_ts >= recent_cutoff:
            tail_start = max(start_ts, recent_cutoff)
            recent_df = _fetch_funding_history_api(
                client,
                inst_id,
                tail_start,
                end_ts,
                limiter=limiter,
                allow_holdout_download=allow_holdout_download,
            )
            if not recent_df.empty:
                settlement_parts.append(recent_df)
                sources_used.append("funding_rate_history")

    if settlement_parts:
        # Keep first so realized archive tiers (1-3) are never overwritten by Tier 4 indicative rates.
        all_settlements = pd.concat(settlement_parts, ignore_index=True).drop_duplicates(
            subset=["dt_hr"], keep="first"
        )
        # Drop any settlement inside the locked holdout window so fwd_funding_1d on 2025-10-31 stays NaN.
        if not allow_holdout_download:
            holdout_ts = pd.Timestamp(HOLDOUT_START, tz="UTC")
            all_settlements = all_settlements.loc[all_settlements["dt_hr"] < holdout_ts].copy()
        funding_df = aggregate_funding_settlements(all_settlements)
    else:
        funding_df = pd.DataFrame(columns=["timestamp", "funding_1d", "fwd_funding_1d"])

    merged = candles_df.merge(mark_df, on="timestamp", how="left")
    merged = merged.merge(index_df, on="timestamp", how="left")
    merged = merged.merge(funding_df, on="timestamp", how="left")

    valid_idx = merged["index_close"].notna() & (merged["index_close"] > 0.0) & merged["mark_close"].notna()
    merged["basis_close"] = np.where(
        valid_idx,
        (merged["mark_close"] - merged["index_close"]) / merged["index_close"].where(valid_idx),
        np.nan,
    )
    merged["raw_symbol"] = inst_id
    merged["symbol"] = dash_symbol
    merged = merged.sort_values("timestamp").reset_index(drop=True)

    meta = {
        "raw_symbol": raw_symbol,
        "inst_id": inst_id,
        "symbol": dash_symbol,
        "rows": int(len(merged)),
        "first_date": merged["timestamp"].min().strftime("%Y-%m-%d"),
        "last_date": merged["timestamp"].max().strftime("%Y-%m-%d"),
        "basis_coverage_pct": round(float(merged["basis_close"].notna().mean() * 100.0), 2),
        "funding_coverage_pct": round(float(merged["funding_1d"].notna().mean() * 100.0), 2),
        "fwd_funding_coverage_pct": round(float(merged["fwd_funding_1d"].notna().mean() * 100.0), 2),
        "funding_source": "+".join(sources_used) if sources_used else "none",
        "status": "ok",
    }
    return merged, meta


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    df.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, path)


def _atomic_write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _compute_lag_alignment_rows(
    okx_series: pd.Series,
    ref_series: pd.Series,
    metric_label: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    okx_s = okx_series.sort_index()
    ref_s = ref_series.sort_index()
    for lag in (-1, 0, 1):
        shifted = okx_s.copy()
        shifted.index = shifted.index + pd.Timedelta(days=lag)
        aligned = pd.concat([shifted.rename("okx"), ref_s.rename("ref")], axis=1).dropna()
        if len(aligned) < 3:
            rows.append({"metric": metric_label, "lag": lag, "n": len(aligned), "corr": float("nan"), "mae": float("nan")})
            continue
        corr = float(aligned["okx"].corr(aligned["ref"]))
        mae = float((aligned["okx"] - aligned["ref"]).abs().mean())
        rows.append({"metric": metric_label, "lag": lag, "n": len(aligned), "corr": corr, "mae": mae})
    return rows


def run_probe(*, console: Console | None = None) -> None:
    """Stage 0 probe: verify OKX keyless endpoints & bar=1Dutc alignment with zero disk writes."""
    active = console if console is not None else Console()
    table_box = _safe_box(active)
    limiter = _RateLimiter(rps=5.0)
    results: list[tuple[str, str, str]] = []

    sample_candles = pd.DataFrame()
    sample_funding = pd.DataFrame()

    with httpx.Client(
        timeout=20.0,
        headers={"User-Agent": "rl-stocks-research/1.0"},
        follow_redirects=True,
    ) as client:
        # 1. BTC-USDT-SWAP 1Dutc candles (live freshness check)
        c_payload = okx_get_json(
            client,
            f"{BASE_URL}/api/v5/market/history-candles",
            params={"instId": "BTC-USDT-SWAP", "bar": OKX_BAR, "limit": "30"},
            limiter=limiter,
        )
        c_rows = (c_payload or {}).get("data") or []
        sample_candles = parse_okx_candles(c_rows)
        results.append(
            (
                "market/history-candles (bar=1Dutc)",
                "OK" if not sample_candles.empty else "EMPTY",
                f"{len(sample_candles)} bars"
                + (
                    f" ({sample_candles['timestamp'].min():%Y-%m-%d}..{sample_candles['timestamp'].max():%Y-%m-%d})"
                    if not sample_candles.empty
                    else ""
                ),
            )
        )

        # 2. Mark price candles
        m_payload = okx_get_json(
            client,
            f"{BASE_URL}/api/v5/market/history-mark-price-candles",
            params={"instId": "BTC-USDT-SWAP", "bar": OKX_BAR, "limit": "10"},
            limiter=limiter,
        )
        m_df = parse_okx_price_candles((m_payload or {}).get("data") or [], "mark_close")
        results.append(("market/history-mark-price-candles", "OK" if not m_df.empty else "EMPTY", f"{len(m_df)} bars"))

        # 3. Index price candles
        i_payload = okx_get_json(
            client,
            f"{BASE_URL}/api/v5/market/history-index-candles",
            params={"instId": "BTC-USDT", "bar": OKX_BAR, "limit": "10"},
            limiter=limiter,
        )
        i_df = parse_okx_price_candles((i_payload or {}).get("data") or [], "index_close")
        results.append(("market/history-index-candles", "OK" if not i_df.empty else "EMPTY", f"{len(i_df)} bars"))

        # 4. Recent funding-rate-history
        f_payload = okx_get_json(
            client,
            f"{BASE_URL}/api/v5/public/funding-rate-history",
            params={"instId": "BTC-USDT-SWAP", "limit": "30"},
            limiter=limiter,
        )
        f_rows = (f_payload or {}).get("data") or []
        results.append(("public/funding-rate-history", "OK" if f_rows else "EMPTY", f"{len(f_rows)} settlements"))

        # 5. Historical module=3 archive probe + matching 2024-06 dev candles (in memory, zero disk writes).
        b_ms = int(pd.Timestamp("2024-06-01", tz="UTC").timestamp() * 1000)
        e_ms = int(pd.Timestamp("2024-06-30 23:59:59", tz="UTC").timestamp() * 1000)
        dev_after_ms = int(pd.Timestamp("2024-07-02", tz="UTC").timestamp() * 1000)
        dev_c_payload = okx_get_json(
            client,
            f"{BASE_URL}/api/v5/market/history-candles",
            params={"instId": "BTC-USDT-SWAP", "bar": OKX_BAR, "after": str(dev_after_ms), "limit": "40"},
            limiter=limiter,
        )
        align_candles = parse_okx_candles((dev_c_payload or {}).get("data") or [])
        mdh_payload = okx_get_json(
            client,
            f"{BASE_URL}/api/v5/public/market-data-history",
            params={
                "module": "3",
                "instType": "SWAP",
                "instFamilyList": "BTC-USDT",
                "dateAggrType": "monthly",
                "begin": str(b_ms),
                "end": str(e_ms),
            },
            limiter=limiter,
        )
        mdh_urls = _extract_archive_urls(mdh_payload or {})
        if mdh_urls:
            raw_zip = _download_bytes(client, mdh_urls[0], limiter=limiter)
            if raw_zip is not None:
                sample_funding = parse_okx_funding_csv_bytes(raw_zip, inst_id="BTC-USDT-SWAP")
                results.append(
                    (
                        "market-data-history module=3 (2024-06)",
                        "OK" if not sample_funding.empty else "EMPTY",
                        f"{len(sample_funding)} days in memory",
                    )
                )
            else:
                results.append(("market-data-history module=3 (2024-06)", "FAIL", "ZIP download returned None"))
        else:
            results.append(("market-data-history module=3 (2024-06)", "EMPTY", "No archive URLs returned"))

    probe_tbl = Table(box=table_box, header_style="bold cyan")
    probe_tbl.add_column("Endpoint", style="bold white")
    probe_tbl.add_column("Status", justify="center")
    probe_tbl.add_column("Detail")
    for name, status, detail in results:
        style = "bold green" if status == "OK" else ("yellow" if status == "EMPTY" else "bold red")
        probe_tbl.add_row(name, Text(status, style=style), detail)
    active.print(Panel(probe_tbl, title="OKX Stage 0 Probe (zero disk writes)", box=table_box, border_style="blue"))

    # Optional lag -1/0/+1 alignment check against locally cached HL/BN dev panels (< 2025-11-01).
    cutoff = pd.Timestamp(HOLDOUT_START, tz="UTC")
    align_rows: list[dict[str, Any]] = []
    for venue, path in (("HL", HL_PANEL_PATH), ("BN", BN_PANEL_PATH)):
        if not path.exists():
            active.print(Text(f"Note: cached {venue} panel not found at {path}; skipping {venue} lag check.", style="dim"))
            continue
        ref_panel = pd.read_parquet(path)
        ref_panel["timestamp"] = pd.to_datetime(ref_panel["timestamp"], utc=True)
        btc = ref_panel.loc[
            (ref_panel["symbol"] == "BTC-USD") & (ref_panel["timestamp"] < cutoff)
        ].sort_values("timestamp")
        if btc.empty:
            continue
        btc_idx = btc.set_index("timestamp")
        if not sample_funding.empty and "funding_1d" in btc_idx.columns:
            okx_f = sample_funding.loc[sample_funding["timestamp"] < cutoff].set_index("timestamp")["funding_1d"]
            align_rows.extend(_compute_lag_alignment_rows(okx_f, btc_idx["funding_1d"], f"funding vs {venue}"))
        if not align_candles.empty and "close" in btc_idx.columns:
            okx_ret = align_candles.loc[align_candles["timestamp"] < cutoff].set_index("timestamp")["close"].pct_change()
            ref_ret = btc_idx["close"].pct_change()
            align_rows.extend(_compute_lag_alignment_rows(okx_ret, ref_ret, f"ret_1d vs {venue}"))

    if align_rows:
        at = Table(box=table_box, header_style="bold cyan")
        at.add_column("Comparison", style="bold white")
        at.add_column("Lag (d)", justify="right")
        at.add_column("N", justify="right")
        at.add_column("Corr", justify="right")
        at.add_column("MAE", justify="right")
        for r in align_rows:
            corr_s = f"{r['corr']:+.4f}" if np.isfinite(r["corr"]) else "-"
            mae_s = f"{r['mae']:.6f}" if np.isfinite(r["mae"]) else "-"
            at.add_row(r["metric"], f"{r['lag']:+d}", str(r["n"]), corr_s, mae_s)
        active.print(Panel(at, title="BTC-USDT-SWAP Lag Alignment Check (dev < 2025-11-01)", box=table_box, border_style="cyan"))


def _render_fetch_summary(
    manifest: dict[str, Any],
    manifest_symbols: list[dict[str, Any]],
    parquet_path: Path,
    manifest_path: Path,
    console: Console,
) -> None:
    table_box = _safe_box(console)
    header = Text()
    header.append("OKX USDT-SWAP Panel Saved\n", style="bold white")
    header.append(f"Window: {manifest['start']} .. {manifest['end']}  |  bar={OKX_BAR}\n", style="dim")
    header.append(
        f"Symbols: {manifest['symbol_count']}  |  Rows: {manifest['total_rows']:,}  |  "
        f"Date span: {manifest['date_min']} .. {manifest['date_max']}\n",
        style="cyan",
    )
    header.append(f"Parquet: {parquet_path}\nManifest: {manifest_path}", style="dim")
    console.print(Panel(header, title="OKX Fetch Summary", box=table_box, border_style="green"))

    tbl = Table(box=table_box, header_style="bold cyan")
    tbl.add_column("Symbol", style="bold white")
    tbl.add_column("InstId")
    tbl.add_column("Rows", justify="right")
    tbl.add_column("Basis %", justify="right")
    tbl.add_column("Fund %", justify="right")
    tbl.add_column("FwdF %", justify="right")
    tbl.add_column("Source")
    tbl.add_column("Status")
    for m in sorted(manifest_symbols, key=lambda x: x["raw_symbol"]):
        tbl.add_row(
            str(m.get("symbol", "-")),
            str(m.get("inst_id", "-")),
            str(m.get("rows", 0)),
            f"{m['basis_coverage_pct']:.1f}" if "basis_coverage_pct" in m else "-",
            f"{m['funding_coverage_pct']:.1f}" if "funding_coverage_pct" in m else "-",
            f"{m['fwd_funding_coverage_pct']:.1f}" if "fwd_funding_coverage_pct" in m else "-",
            str(m.get("funding_source", "-")),
            str(m.get("status", m.get("error", "-")))[:24],
        )
    console.print(tbl)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch keyless OKX USDT-SWAP daily signal panel.")
    parser.add_argument("--probe", action="store_true", help="Run Stage 0 endpoint probe (zero disk writes).")
    parser.add_argument("--start", default=DEFAULT_START, help="Start date YYYY-MM-DD (UTC).")
    parser.add_argument("--end", default=DEFAULT_END, help="End date YYYY-MM-DD (UTC).")
    parser.add_argument(
        "--allow-holdout-download",
        action="store_true",
        help="Explicitly allow downloading dates >= 2025-11-01 (locked holdout).",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Write partial panel even if one or more symbols raised fetch errors.",
    )
    parser.add_argument("--max-workers", type=int, default=6, help="Concurrent symbol workers.")
    parser.add_argument("--rps", type=float, default=8.0, help="Shared rate limit (requests/sec).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output artifacts directory.")
    parser.add_argument("--symbols", default="", help="Optional comma-separated Binance raw symbols override.")
    args = parser.parse_args()

    console = Console()
    if args.probe:
        run_probe(console=console)
        return

    start_ts, end_ts = validate_date_window(
        args.start,
        args.end,
        allow_holdout_download=args.allow_holdout_download,
    )
    symbols = (
        [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
        if args.symbols
        else list(UNIVERSE_56)
    )
    limiter = _RateLimiter(rps=args.rps)
    order_record_cache = _MonthlyOrderRecordCache()

    frames: list[pd.DataFrame] = []
    manifest_symbols: list[dict[str, Any]] = []

    with sweep_progress("OKX Fetch", len(symbols), console=console) as progress:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as pool:
            futs = {
                pool.submit(
                    fetch_symbol,
                    sym,
                    start_ts,
                    end_ts,
                    limiter=limiter,
                    order_record_cache=order_record_cache,
                    allow_holdout_download=args.allow_holdout_download,
                ): sym
                for sym in symbols
            }
            for fut in concurrent.futures.as_completed(futs):
                sym = futs[fut]
                try:
                    frame, meta = fut.result()
                    manifest_symbols.append(meta)
                    if not frame.empty:
                        frames.append(frame)
                    progress.update(status=f"{sym} rows={meta['rows']}")
                    progress.advance(1, counted=meta["rows"] > 0)
                except Exception as exc:
                    manifest_symbols.append(
                        {
                            "raw_symbol": sym,
                            "inst_id": binance_to_okx_inst_id(sym),
                            "symbol": binance_to_dashboard_symbol(sym),
                            "rows": 0,
                            "status": "error",
                            "error": str(exc),
                        }
                    )
                    progress.update(status=f"{sym} ERROR")
                    progress.advance(1, counted=False)

    errors = [m for m in manifest_symbols if m.get("status") == "error"]
    if errors and not args.allow_partial:
        failed_list = ", ".join(sorted(m["raw_symbol"] for m in errors))
        raise RuntimeError(
            f"Fetch failed for {len(errors)} symbol(s) [{failed_list}]; refusing to overwrite "
            "existing panel (pass --allow-partial to override)."
        )

    if not frames:
        raise RuntimeError("No data fetched from okx.com.")

    panel = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["timestamp", "symbol"], kind="mergesort")
        .reset_index(drop=True)
    )
    holdout_ts = pd.Timestamp(HOLDOUT_START, tz="UTC")
    if not args.allow_holdout_download:
        if panel["timestamp"].max() >= holdout_ts:
            raise RuntimeError(
                f"Safety abort: fetched OKX panel reached {panel['timestamp'].max()} >= {HOLDOUT_START}."
            )
        boundary_day = holdout_ts - pd.Timedelta(days=1)
        boundary_rows = panel.loc[panel["timestamp"] == boundary_day]
        if not boundary_rows.empty and boundary_rows["fwd_funding_1d"].notna().any():
            raise RuntimeError(
                f"Safety abort: fwd_funding_1d on {boundary_day:%Y-%m-%d} contains holdout settlements."
            )

    parquet_path = args.out_dir / "okx_panel_1d.parquet"
    manifest_path = args.out_dir / "fetch_manifest.json"
    _atomic_write_parquet(panel, parquet_path)

    manifest = {
        "source": "www.okx.com/api/v5/public (keyless)",
        "bar": OKX_BAR,
        "start": start_ts.strftime("%Y-%m-%d"),
        "end": end_ts.strftime("%Y-%m-%d"),
        "holdout_start": HOLDOUT_START,
        "allow_holdout_download": bool(args.allow_holdout_download),
        "symbol_count": len(frames),
        "total_rows": int(len(panel)),
        "date_min": panel["timestamp"].min().strftime("%Y-%m-%d"),
        "date_max": panel["timestamp"].max().strftime("%Y-%m-%d"),
        "symbols": sorted(manifest_symbols, key=lambda m: m["raw_symbol"]),
    }
    _atomic_write_json(manifest, manifest_path)
    _render_fetch_summary(manifest, manifest_symbols, parquet_path, manifest_path, console)


if __name__ == "__main__":
    main()
