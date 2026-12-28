"""Keyless historical downloader for Hyperliquid USD-M perpetual futures.

Bulk funding source (`--funding-source hf`, default):
  - Hugging Face `ironflow/hyperliquid-funding` monthly Parquet files (`data/YYYY-MM.parquet`),
    collected directly from Hyperliquid `fundingHistory` (bit-for-bit verified against live `/info`;
    CC-BY-NC-4.0, personal research use).
  - Hyperliquid public `POST https://api.hyperliquid.xyz/info` `candleSnapshot` (1 call/coin)
    for daily OHLCV and `metaAndAssetCtxs` (1 call) for universe selection.

Live REST fallback (`--funding-source rest`, used for trailing delta/live snapshots):
  - Paginates Hyperliquid `fundingHistory` (45 weight per 500-row batch under 1,200/min IP budget).

Applies the exact same causal funding boundary as Binance Vision (`crypto_carry_v1`):
  - funding_1d(D):     sum of settlements inside [D 00:00, D 23:59] UTC
  - fwd_funding_1d(D): sum of settlements inside (D+1 00:00, D+2 00:00] UTC
  - basis_close(D):    last hourly `premium` inside [D 00:00, D 23:59] UTC

Usage:
    python -m experiments.hyperliquid_carry_v1.fetch_data --funding-source hf --max-coins 65
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import random
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from experiments.crypto_carry_v1.fetch_data import UNIVERSE_56

INFO_URL = "https://api.hyperliquid.xyz/info"
HF_DATASET_API_URL = "https://huggingface.co/api/datasets/ironflow/hyperliquid-funding"
HF_FILE_BASE_URL = "https://huggingface.co/datasets/ironflow/hyperliquid-funding/resolve/main"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "artifacts"
FUNDING_BATCH_LIMIT = 500
# Binance base symbols (e.g. BTCUSDT -> BTC) for cross-venue overlap priority.
BINANCE_BASE_SYMBOLS: frozenset[str] = frozenset(
    s[:-4] if s.endswith("USDT") else s for s in UNIVERSE_56
)


def hl_to_dashboard_symbol(raw_coin: str) -> str:
    """Convert Hyperliquid coin name (`BTC`, `kPEPE`) to TradeView form (`BTC-USD`)."""
    return f"{raw_coin.strip().upper()}-USD"


def parse_hl_candles(raw_candles: list[dict[str, Any]], raw_coin: str) -> pd.DataFrame:
    """Parse Hyperliquid `1d` candleSnapshot rows into clean daily OHLCV."""
    empty_cols = [
        "timestamp", "open", "high", "low", "close",
        "volume", "quote_volume", "count",
    ]
    if not raw_candles:
        return pd.DataFrame(columns=empty_cols)

    df = pd.DataFrame(raw_candles)
    required = ("t", "o", "h", "l", "c", "v")
    if any(col not in df.columns for col in required):
        return pd.DataFrame(columns=empty_cols)

    out = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                pd.to_numeric(df["t"], errors="coerce"), unit="ms", utc=True
            ).dt.floor("D"),
            "open": pd.to_numeric(df["o"], errors="coerce"),
            "high": pd.to_numeric(df["h"], errors="coerce"),
            "low": pd.to_numeric(df["l"], errors="coerce"),
            "close": pd.to_numeric(df["c"], errors="coerce"),
            "volume": pd.to_numeric(df["v"], errors="coerce"),
            "count": pd.to_numeric(df["n"], errors="coerce") if "n" in df.columns else 0.0,
        }
    )
    out = out.dropna(subset=["timestamp", "open", "high", "low", "close", "volume"])
    out["quote_volume"] = out["volume"] * out["close"]
    valid = (out["close"] > 0.0) & (out["volume"] > 0.0) & (out["quote_volume"] > 0.0)
    out = (
        out.loc[valid, empty_cols]
        .drop_duplicates(subset=["timestamp"], keep="last")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    out["raw_symbol"] = raw_coin
    out["symbol"] = hl_to_dashboard_symbol(raw_coin)
    return out


def aggregate_hl_funding_df(
    df: pd.DataFrame,
    allowed_coins: set[str] | None = None,
) -> pd.DataFrame:
    """Aggregate hourly Hyperliquid funding DataFrame (`ironflow` schema) into causal daily rows.

    Filters out HIP-3 builder-dex markets (`dex` non-empty) so only native Hyperliquid
    perps remain. Exact boundaries (after rounding +ms jitter to nearest 1h):
      - causal `funding_1d(D)`:         sum over [D 00:00, D 23:59] UTC
      - post-entry `fwd_funding_1d(D)`: sum over (D+1 00:00, D+2 00:00] UTC
      - causal `basis_close(D)`:        last hourly `premium` in [D 00:00, D 23:59] UTC
    """
    empty_cols = ["coin", "timestamp", "funding_1d", "fwd_funding_1d", "basis_close"]
    if df.empty or "timestamp" not in df.columns or "funding_rate" not in df.columns:
        return pd.DataFrame(columns=empty_cols)

    work = df.copy()
    if "dex" in work.columns:
        native_mask = work["dex"].isna() | (work["dex"].astype(str).str.strip() == "")
        work = work.loc[native_mask]
    if "coin" not in work.columns:
        return pd.DataFrame(columns=empty_cols)
    if allowed_coins is not None:
        work = work.loc[work["coin"].isin(allowed_coins)]
    if work.empty:
        return pd.DataFrame(columns=empty_cols)

    work = work.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True, errors="coerce")
    work["funding_rate"] = pd.to_numeric(work["funding_rate"], errors="coerce")
    if "premium" in work.columns:
        work["premium"] = pd.to_numeric(work["premium"], errors="coerce")
    else:
        work["premium"] = float("nan")

    work = work.dropna(subset=["coin", "timestamp", "funding_rate"])
    if work.empty:
        return pd.DataFrame(columns=empty_cols)

    work["dt_hr"] = work["timestamp"].dt.round("1h")
    work = work.sort_values(["coin", "timestamp"]).drop_duplicates(
        subset=["coin", "dt_hr"], keep="last"
    )
    work["causal_day"] = work["dt_hr"].dt.floor("D")
    # Subtract 1s before flooring so exact D+1 00:00 UTC maps to entry day D-1
    # (already settled at bar D close), matching Binance Vision exactly.
    work["entry_day"] = (work["dt_hr"] - pd.Timedelta(seconds=1)).dt.floor("D") - pd.Timedelta(days=1)

    causal = (
        work.groupby(["coin", "causal_day"], sort=True)["funding_rate"]
        .sum()
        .rename("funding_1d")
    )
    basis = (
        work.groupby(["coin", "causal_day"], sort=True)["premium"]
        .last()
        .rename("basis_close")
    )
    fwd = (
        work.groupby(["coin", "entry_day"], sort=True)["funding_rate"]
        .sum()
        .rename("fwd_funding_1d")
    )
    causal.index.names = ["coin", "timestamp"]
    basis.index.names = ["coin", "timestamp"]
    fwd.index.names = ["coin", "timestamp"]

    out = pd.concat([causal, fwd, basis], axis=1).reset_index()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    return out[empty_cols].sort_values(["coin", "timestamp"]).reset_index(drop=True)


def aggregate_hl_funding(raw_funding: list[dict[str, Any]]) -> pd.DataFrame:
    """Aggregate live Hyperliquid `/info` fundingHistory JSON rows into causal daily columns."""
    empty_cols = ["timestamp", "funding_1d", "fwd_funding_1d", "basis_close"]
    if not raw_funding:
        return pd.DataFrame(columns=empty_cols)

    df = pd.DataFrame(raw_funding)
    if "time" not in df.columns or "fundingRate" not in df.columns:
        return pd.DataFrame(columns=empty_cols)

    norm = pd.DataFrame(
        {
            "coin": df["coin"] if "coin" in df.columns else "__single__",
            "dex": "",
            "timestamp": pd.to_datetime(pd.to_numeric(df["time"], errors="coerce"), unit="ms", utc=True),
            "funding_rate": pd.to_numeric(df["fundingRate"], errors="coerce"),
            "premium": pd.to_numeric(df["premium"], errors="coerce") if "premium" in df.columns else float("nan"),
        }
    )
    agg = aggregate_hl_funding_df(norm)
    if agg.empty:
        return pd.DataFrame(columns=empty_cols)
    return agg[empty_cols].sort_values("timestamp").reset_index(drop=True)


def assemble_hl_symbol_frame(
    candles_df: pd.DataFrame,
    funding_df: pd.DataFrame,
    raw_coin: str,
) -> pd.DataFrame:
    """Left-join daily aggregated funding & premium onto valid daily candles."""
    if candles_df.empty:
        return pd.DataFrame()
    if funding_df.empty:
        merged = candles_df.assign(
            funding_1d=float("nan"),
            fwd_funding_1d=float("nan"),
            basis_close=float("nan"),
        )
    else:
        join_cols = ["timestamp", "funding_1d", "fwd_funding_1d", "basis_close"]
        merged = candles_df.merge(funding_df[join_cols], on="timestamp", how="left")
    merged["raw_symbol"] = raw_coin
    merged["symbol"] = hl_to_dashboard_symbol(raw_coin)
    return merged.sort_values("timestamp").reset_index(drop=True)


class _RateLimiter:
    """Simple thread-safe pacing gate to stay comfortably under Hyperliquid IP limits."""

    def __init__(self, min_interval_sec: float = 1.5) -> None:
        self._min_interval = min_interval_sec
        self._lock = threading.Lock()
        self._next_ok = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._next_ok:
                sleep_for = self._next_ok - now
                self._next_ok += self._min_interval
            else:
                sleep_for = 0.0
                self._next_ok = now + self._min_interval
        if sleep_for > 0.0:
            time.sleep(sleep_for)


def _post_info(
    client: httpx.Client,
    payload: dict[str, Any],
    limiter: _RateLimiter,
    retries: int = 6,
) -> Any:
    """POST to Hyperliquid /info with pacing and exponential backoff on 429/5xx."""
    for attempt in range(retries):
        limiter.wait()
        try:
            resp = client.post(INFO_URL, json=payload)
            if resp.status_code == 429 or 500 <= resp.status_code < 600:
                if attempt == retries - 1:
                    resp.raise_for_status()
                backoff = min(30.0, 2.0 * (2 ** attempt)) + random.uniform(0.0, 0.5)
                time.sleep(backoff)
                continue
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError:
            if attempt == retries - 1:
                raise
            backoff = min(30.0, 1.5 * (2 ** attempt)) + random.uniform(0.0, 0.4)
            time.sleep(backoff)
    raise RuntimeError(f"Exhausted retries for payload type={payload.get('type')}")


def select_universe(
    meta_and_ctxs: list[Any],
    max_coins: int = 65,
) -> list[dict[str, Any]]:
    """Prioritize all Binance UNIVERSE_56 overlaps (incl. delisted), then top HL volume."""
    universe = meta_and_ctxs[0]["universe"]
    ctxs = meta_and_ctxs[1]
    entries: list[dict[str, Any]] = []
    for u, ctx in zip(universe, ctxs):
        name = str(u["name"])
        entries.append(
            {
                "coin": name,
                "is_delisted": bool(u.get("isDelisted", False)),
                "day_ntl_vlm": float(ctx.get("dayNtlVlm", 0.0) or 0.0),
                "is_binance_overlap": name.upper() in BINANCE_BASE_SYMBOLS,
            }
        )

    overlaps = sorted(
        [e for e in entries if e["is_binance_overlap"]],
        key=lambda e: (e["is_delisted"], -e["day_ntl_vlm"]),
    )
    others = sorted(
        [e for e in entries if not e["is_binance_overlap"] and not e["is_delisted"]],
        key=lambda e: -e["day_ntl_vlm"],
    )

    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for e in overlaps + others:
        if e["coin"] in seen:
            continue
        selected.append(e)
        seen.add(e["coin"])
        if len(selected) >= max_coins:
            break

    if "BTC" not in seen:
        btc = [e for e in entries if e["coin"] == "BTC"]
        if btc:
            selected = btc + selected[:-1]
    return selected


def _download_hf_month(
    rfilename: str,
    allowed_coins: set[str],
) -> pd.DataFrame:
    url = f"{HF_FILE_BASE_URL}/{rfilename}"
    with httpx.Client(timeout=45.0, follow_redirects=True) as client:
        resp = client.get(url)
        resp.raise_for_status()
    df = pd.read_parquet(io.BytesIO(resp.content))
    if "dex" in df.columns:
        df = df.loc[df["dex"].isna() | (df["dex"].astype(str).str.strip() == "")]
    df = df.loc[df["coin"].isin(allowed_coins)]
    return df[["timestamp", "coin", "dex", "funding_rate", "premium"]].copy()


def fetch_hf_funding_daily(
    allowed_coins: set[str],
    start_ym: str,
    end_ym: str = "",
    max_workers: int = 6,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Download `ironflow/hyperliquid-funding` monthly Parquets and aggregate causally.

    Raw hourly rows are concatenated across month boundaries BEFORE aggregation so
    exact `D+2 00:00` UTC settlements map cleanly back to the prior month's last day.
    """
    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        meta = client.get(HF_DATASET_API_URL).json()
    files = sorted(
        s["rfilename"]
        for s in meta.get("siblings", [])
        if s["rfilename"].startswith("data/") and s["rfilename"].endswith(".parquet")
    )
    selected_files = []
    for rf in files:
        ym = Path(rf).stem  # YYYY-MM
        if ym < start_ym:
            continue
        if end_ym and ym > end_ym:
            continue
        selected_files.append(rf)

    print(
        f"Downloading {len(selected_files)} monthly funding Parquets from ironflow/hyperliquid-funding "
        f"({Path(selected_files[0]).stem}..{Path(selected_files[-1]).stem})...",
        flush=True,
    )
    parts: list[pd.DataFrame] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_download_hf_month, rf, allowed_coins): rf for rf in selected_files}
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            rf = futs[fut]
            part = fut.result()
            if not part.empty:
                parts.append(part)
            if idx % 10 == 0 or idx == len(selected_files):
                print(f"  [HF {idx:02d}/{len(selected_files):02d}] latest={Path(rf).stem}", flush=True)

    raw_all = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    daily = aggregate_hl_funding_df(raw_all, allowed_coins=allowed_coins)
    hf_meta = {
        "funding_source": "huggingface:ironflow/hyperliquid-funding",
        "hf_months_count": len(selected_files),
        "hf_first_month": Path(selected_files[0]).stem if selected_files else None,
        "hf_last_month": Path(selected_files[-1]).stem if selected_files else None,
        "hf_raw_hourly_rows": int(len(raw_all)),
        "hf_daily_rows": int(len(daily)),
    }
    return daily, hf_meta


def fetch_funding_history(
    client: httpx.Client,
    coin: str,
    start_ms: int,
    end_ms: int,
    limiter: _RateLimiter,
) -> list[dict[str, Any]]:
    """Paginate Hyperliquid fundingHistory (500 hourly rows per call; ~45 IP weight/call)."""
    rows: list[dict[str, Any]] = []
    cursor = start_ms
    prev_max_ts = -1

    while cursor < end_ms:
        batch = _post_info(
            client,
            {
                "type": "fundingHistory",
                "coin": coin,
                "startTime": cursor,
                "endTime": end_ms,
            },
            limiter=limiter,
        )
        if not isinstance(batch, list) or not batch:
            break
        rows.extend(batch)
        max_ts = max(int(r["time"]) for r in batch if "time" in r)
        if max_ts <= prev_max_ts or len(batch) < FUNDING_BATCH_LIMIT:
            break
        prev_max_ts = max_ts
        cursor = max_ts + 1

    return rows


def fetch_coin(
    entry: dict[str, Any],
    start_ms: int,
    end_ms: int,
    limiter: _RateLimiter,
    funding_source: str = "hf",
    hf_funding_by_coin: dict[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    coin = entry["coin"]
    with httpx.Client(
        timeout=25.0,
        headers={"User-Agent": "rl-stocks-research/1.0"},
        follow_redirects=True,
    ) as client:
        raw_candles = _post_info(
            client,
            {
                "type": "candleSnapshot",
                "req": {
                    "coin": coin,
                    "interval": "1d",
                    "startTime": start_ms,
                    "endTime": end_ms,
                },
            },
            limiter=limiter,
        )
        candles_df = parse_hl_candles(raw_candles if isinstance(raw_candles, list) else [], coin)
        if candles_df.empty:
            return pd.DataFrame(), {
                "raw_symbol": coin,
                "symbol": hl_to_dashboard_symbol(coin),
                "rows": 0,
                "is_delisted": entry["is_delisted"],
                "is_binance_overlap": entry["is_binance_overlap"],
            }

        if funding_source == "hf":
            funding_df = (hf_funding_by_coin or {}).get(coin, pd.DataFrame())
            raw_funding_rows = 0
        else:
            coin_start_ms = max(start_ms, int(candles_df["timestamp"].min().timestamp() * 1000))
            raw_funding = fetch_funding_history(client, coin, coin_start_ms, end_ms, limiter=limiter)
            funding_df = aggregate_hl_funding(raw_funding)
            raw_funding_rows = len(raw_funding)

    frame = assemble_hl_symbol_frame(candles_df, funding_df, coin)
    meta = {
        "raw_symbol": coin,
        "symbol": hl_to_dashboard_symbol(coin),
        "rows": int(len(frame)),
        "funding_batches_rows": int(raw_funding_rows),
        "is_delisted": entry["is_delisted"],
        "is_binance_overlap": entry["is_binance_overlap"],
        "day_ntl_vlm": round(entry["day_ntl_vlm"], 2),
        "first_date": frame["timestamp"].min().strftime("%Y-%m-%d"),
        "last_date": frame["timestamp"].max().strftime("%Y-%m-%d"),
        "funding_coverage_pct": round(float(frame["funding_1d"].notna().mean() * 100.0), 2),
        "fwd_funding_coverage_pct": round(float(frame["fwd_funding_1d"].notna().mean() * 100.0), 2),
        "basis_coverage_pct": round(float(frame["basis_close"].notna().mean() * 100.0), 2),
    }
    return frame, meta


def _parse_date_ms(date_str: str) -> int:
    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Hyperliquid USD-M perp daily panel.")
    parser.add_argument("--start", default="2023-05-01", help="Start date YYYY-MM-DD (UTC).")
    parser.add_argument("--end", default="", help="Optional end date YYYY-MM-DD (UTC); default now.")
    parser.add_argument(
        "--funding-source",
        default="hf",
        choices=["hf", "rest"],
        help="Funding history source: 'hf' (bulk Parquet) or 'rest' (live paginated /info).",
    )
    parser.add_argument("--max-coins", type=int, default=65, help="Max coins (Binance overlaps first).")
    parser.add_argument("--max-workers", type=int, default=2, help="Concurrent candleSnapshot workers.")
    parser.add_argument("--min-interval", type=float, default=1.5, help="Seconds between /info requests.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory.")
    args = parser.parse_args()

    start_ms = _parse_date_ms(args.start)
    end_ms = _parse_date_ms(args.end) if args.end else int(time.time() * 1000)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    limiter = _RateLimiter(min_interval_sec=args.min_interval)
    t0 = time.monotonic()

    with httpx.Client(timeout=25.0, headers={"User-Agent": "rl-stocks-research/1.0"}) as client:
        meta_and_ctxs = _post_info(client, {"type": "metaAndAssetCtxs"}, limiter=limiter)
    universe = select_universe(meta_and_ctxs, max_coins=args.max_coins)
    allowed_coins = {e["coin"] for e in universe}

    hf_funding_by_coin: dict[str, pd.DataFrame] = {}
    hf_meta: dict[str, Any] = {"funding_source": "rest:api.hyperliquid.xyz/info"}
    if args.funding_source == "hf":
        start_ym = args.start[:7]
        end_ym = args.end[:7] if args.end else ""
        hf_daily, hf_meta = fetch_hf_funding_daily(allowed_coins, start_ym=start_ym, end_ym=end_ym)
        if not hf_daily.empty:
            hf_funding_by_coin = {
                str(c): g.reset_index(drop=True) for c, g in hf_daily.groupby("coin", sort=False)
            }

    n_overlap = sum(1 for e in universe if e["is_binance_overlap"])
    n_delisted = sum(1 for e in universe if e["is_delisted"])
    print(
        f"Fetching {len(universe)} Hyperliquid 1d candles "
        f"({n_overlap} Binance overlaps, {n_delisted} delisted) from {args.start} "
        f"[funding={args.funding_source}]...",
        flush=True,
    )

    frames: list[pd.DataFrame] = []
    manifest_symbols: list[dict[str, Any]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futs = {
            pool.submit(
                fetch_coin,
                e,
                start_ms,
                end_ms,
                limiter,
                funding_source=args.funding_source,
                hf_funding_by_coin=hf_funding_by_coin,
            ): e["coin"]
            for e in universe
        }
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            coin = futs[fut]
            try:
                frame, meta = fut.result()
                manifest_symbols.append(meta)
                if not frame.empty:
                    frames.append(frame)
                tag = "DELIST" if meta.get("is_delisted") else ("OVLP" if meta.get("is_binance_overlap") else "HL")
                print(
                    f"[{idx:02d}/{len(universe):02d}] {coin:<8} [{tag:<6}] rows={meta['rows']:>4} "
                    f"fund={meta.get('funding_coverage_pct', 0):>5.1f}% "
                    f"span={meta.get('first_date', '-')}..{meta.get('last_date', '-')}",
                    flush=True,
                )
            except Exception as exc:
                manifest_symbols.append({"raw_symbol": coin, "rows": 0, "error": str(exc)})
                print(f"[{idx:02d}/{len(universe):02d}] {coin:<8} ERROR: {exc}", flush=True)

    if not frames:
        raise RuntimeError("No data fetched from Hyperliquid.")

    panel = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["timestamp", "symbol"], kind="mergesort")
        .reset_index(drop=True)
    )
    parquet_path = args.out_dir / "panel_1d.parquet"
    panel.to_parquet(parquet_path, index=False)

    manifest = {
        "source": "api.hyperliquid.xyz/info",
        **hf_meta,
        "start": args.start,
        "end_utc": datetime.fromtimestamp(end_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "interval": "1d",
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "symbol_count": len(frames),
        "overlap_count": n_overlap,
        "delisted_count": n_delisted,
        "total_rows": int(len(panel)),
        "date_min": panel["timestamp"].min().strftime("%Y-%m-%d"),
        "date_max": panel["timestamp"].max().strftime("%Y-%m-%d"),
        "symbols": sorted(manifest_symbols, key=lambda m: m["raw_symbol"]),
    }
    manifest_path = args.out_dir / "panel_1d_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        f"\nSaved panel -> {parquet_path} ({len(panel):,} rows, {len(frames)} coins, {manifest['elapsed_sec']}s)\n"
        f"Saved manifest -> {manifest_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
