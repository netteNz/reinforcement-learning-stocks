"""Keyless historical downloader for Binance Vision USD-M perpetual futures archives.

Fetches monthly ZIP archives for:
  - klines (OHLCV + taker buy quote volume)
  - fundingRate (realized funding settlements with jitter-safe causal alignment)
  - premiumIndexKlines (spot-perp basis)

Handles verified Binance Vision quirks:
  1. Pre-2022 klines/premium CSVs are headerless; 2022-04+ and funding CSVs have headers.
  2. Migrated/delisted pairs emit frozen zero-volume "zombie" bars (dropped cleanly).
  3. Funding calc_time has +2–9 ms jitter; timestamps are rounded to nearest hour so
     causal funding_1d(D) covers [D 00:00, D 23:59] UTC and post-entry fwd_funding_1d(D)
     covers (D+1 00:00, D+2 00:00] UTC.

Usage:
    python experiments/crypto_carry_v1/fetch_data.py --start 2021-01 --end 2026-11 --interval 1d
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import time
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "artifacts"
BASE_URL = "https://data.binance.vision/data/futures/um/monthly"

KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "count",
    "taker_buy_volume",
    "taker_buy_quote_volume",
    "ignore",
]
FUNDING_COLUMNS = ["calc_time", "funding_interval_hours", "last_funding_rate"]

# 56-coin survivorship-clean universe verified on data.binance.vision.
UNIVERSE_56: tuple[str, ...] = (
    # Large-cap majors (10)
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT",
    "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT",
    # Legacy L1 / PoW / infra (12)
    "LTCUSDT", "BCHUSDT", "ATOMUSDT", "ETCUSDT", "FILUSDT", "NEARUSDT",
    "ALGOUSDT", "VETUSDT", "HBARUSDT", "ICPUSDT", "TRXUSDT", "XLMUSDT",
    # 2023-2026 cycle L1 / L2 (7)
    "APTUSDT", "ARBUSDT", "OPUSDT", "SUIUSDT", "INJUSDT", "TIAUSDT", "SEIUSDT",
    # DeFi blue chips (7)
    "UNIUSDT", "AAVEUSDT", "MKRUSDT", "CRVUSDT", "SNXUSDT", "COMPUSDT", "SUSHIUSDT",
    # Anti-survivorship: collapses, delistings, rebrands, high-beta alts (20)
    "MATICUSDT", "FTMUSDT", "EOSUSDT", "AXSUSDT", "SANDUSDT",
    "LUNAUSDT", "LUNA2USDT", "FTTUSDT", "SRMUSDT", "WAVESUSDT", "OMGUSDT",
    "RNDRUSDT", "OCEANUSDT", "GMTUSDT", "APEUSDT", "MANAUSDT", "GALAUSDT",
    "FLOWUSDT", "EGLDUSDT", "THETAUSDT",
)


def binance_to_dashboard_symbol(raw_symbol: str) -> str:
    """Convert Binance USD-M perp symbol (BTCUSDT) to TradeView form (BTC-USD)."""
    clean = raw_symbol.strip().upper()
    if clean.endswith("USDT"):
        return f"{clean[:-4]}-USD"
    return clean


def _has_header(text: str) -> bool:
    first_line = text.lstrip().splitlines()[0] if text.strip() else ""
    if not first_line:
        return False
    first_cell = first_line.split(",", 1)[0].strip().strip('"')
    return not first_cell.isdigit()


def _read_csv_with_schema(raw_bytes: bytes, columns: list[str]) -> pd.DataFrame:
    text = raw_bytes.decode("utf-8", errors="replace")
    if not text.strip():
        return pd.DataFrame(columns=columns)
    if _has_header(text):
        df = pd.read_csv(io.StringIO(text))
        # Normalize occasional column-name whitespace.
        df.columns = [str(c).strip() for c in df.columns]
        return df
    return pd.read_csv(io.StringIO(text), header=None, names=columns)


def parse_kline_csv_bytes(raw_bytes: bytes) -> tuple[pd.DataFrame, int]:
    """Parse Binance Vision kline CSV (headered or headerless) and drop zombie rows.

    Returns (clean_df, zombie_rows_dropped).
    """
    df = _read_csv_with_schema(raw_bytes, KLINE_COLUMNS)
    if df.empty:
        return pd.DataFrame(
            columns=[
                "timestamp", "open", "high", "low", "close",
                "volume", "quote_volume", "count", "taker_buy_quote_volume",
            ]
        ), 0

    for col in ("open_time", "open", "high", "low", "close", "volume", "quote_volume", "count", "taker_buy_quote_volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["open_time", "close", "quote_volume", "count"])
    valid_mask = (df["quote_volume"] > 0.0) & (df["count"] > 0.0) & (df["close"] > 0.0)
    zombies_dropped = int((~valid_mask).sum())
    df = df.loc[valid_mask].copy()
    df["timestamp"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True).dt.floor("D")
    keep = ["timestamp", "open", "high", "low", "close", "volume", "quote_volume", "count", "taker_buy_quote_volume"]
    return df[keep].drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True), zombies_dropped


def parse_funding_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Parse Binance Vision fundingRate CSV into causal funding_1d and post-entry fwd_funding_1d.

    Exact boundaries (rounding +2–9 ms jitter to nearest hour):
      - causal funding_1d(D): settlements inside [D 00:00, D 23:59] UTC
      - post-entry fwd_funding_1d(D): settlements inside (D+1 00:00, D+2 00:00] UTC
    """
    df = _read_csv_with_schema(raw_bytes, FUNDING_COLUMNS)
    if df.empty:
        return pd.DataFrame(columns=["timestamp", "funding_1d", "fwd_funding_1d"])

    df["calc_time"] = pd.to_numeric(df["calc_time"], errors="coerce")
    df["last_funding_rate"] = pd.to_numeric(df["last_funding_rate"], errors="coerce")
    df = df.dropna(subset=["calc_time", "last_funding_rate"]).copy()
    if df.empty:
        return pd.DataFrame(columns=["timestamp", "funding_1d", "fwd_funding_1d"])

    dt_hr = pd.to_datetime(df["calc_time"].astype("int64"), unit="ms", utc=True).dt.round("1h")
    df["dt_hr"] = dt_hr
    df = df.drop_duplicates(subset=["dt_hr"], keep="last")

    causal_day = df["dt_hr"].dt.floor("D")
    causal = df.groupby(causal_day)["last_funding_rate"].sum().rename("funding_1d")

    # Subtract 1 second before flooring so exact midnight (D+1 00:00) maps to entry day D-1
    # (excluded from D because it settles ~2 ms after bar D close), while D+1 01:00..D+2 00:00
    # map cleanly to entry day D (handles 1h, 4h, and 8h funding cadences identically).
    entry_day = (df["dt_hr"] - pd.Timedelta(seconds=1)).dt.floor("D") - pd.Timedelta(days=1)
    fwd = df.groupby(entry_day)["last_funding_rate"].sum().rename("fwd_funding_1d")

    out = pd.concat([causal, fwd], axis=1).reset_index().rename(columns={"index": "timestamp", "dt_hr": "timestamp"})
    out.columns = ["timestamp", "funding_1d", "fwd_funding_1d"]
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    return out.sort_values("timestamp").reset_index(drop=True)


def parse_premium_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Parse Binance Vision premiumIndexKlines CSV into daily basis_close."""
    df = _read_csv_with_schema(raw_bytes, KLINE_COLUMNS)
    if df.empty:
        return pd.DataFrame(columns=["timestamp", "basis_close"])

    df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["open_time", "close"]).copy()
    df["timestamp"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True).dt.floor("D")
    out = df[["timestamp", "close"]].rename(columns={"close": "basis_close"})
    return out.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)


def assemble_symbol_frame(
    klines_df: pd.DataFrame,
    funding_df: pd.DataFrame,
    premium_df: pd.DataFrame,
    raw_symbol: str,
) -> pd.DataFrame:
    """Left-join funding and premium basis onto valid daily kline rows."""
    if klines_df.empty:
        return pd.DataFrame()
    merged = klines_df.merge(funding_df, on="timestamp", how="left") if not funding_df.empty else klines_df.assign(funding_1d=float("nan"), fwd_funding_1d=float("nan"))
    merged = merged.merge(premium_df, on="timestamp", how="left") if not premium_df.empty else merged.assign(basis_close=float("nan"))

    merged["taker_buy_ratio"] = merged["taker_buy_quote_volume"] / merged["quote_volume"].replace(0.0, float("nan"))
    merged["taker_buy_ratio"] = merged["taker_buy_ratio"].clip(0.0, 1.0)
    merged["raw_symbol"] = raw_symbol.upper()
    merged["symbol"] = binance_to_dashboard_symbol(raw_symbol)
    return merged.sort_values("timestamp").reset_index(drop=True)


def _month_range(start_ym: str, end_ym: str) -> list[str]:
    periods = pd.period_range(start=start_ym, end=end_ym, freq="M")
    return [p.strftime("%Y-%m") for p in periods]


def _download_zip_csv_bytes(
    client: httpx.Client,
    url: str,
    retries: int = 3,
) -> bytes | None:
    """Download a Binance Vision ZIP archive via keep-alive client; None on 404."""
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
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                return None
            if attempt == retries - 1:
                raise
            time.sleep(0.5 * (2 ** attempt))
        except (httpx.HTTPError, zipfile.BadZipFile):
            if attempt == retries - 1:
                return None
            time.sleep(0.5 * (2 ** attempt))
    return None


def fetch_symbol(raw_symbol: str, months: list[str], interval: str = "1d") -> tuple[pd.DataFrame, dict[str, Any]]:
    kline_parts: list[pd.DataFrame] = []
    funding_parts: list[bytes] = []
    prem_parts: list[pd.DataFrame] = []
    zombies_total = 0
    missing_kline_months = 0

    with httpx.Client(
        timeout=15.0,
        headers={"User-Agent": "rl-stocks-research/1.0"},
        follow_redirects=True,
    ) as client:
        for ym in months:
            k_url = f"{BASE_URL}/klines/{raw_symbol}/{interval}/{raw_symbol}-{interval}-{ym}.zip"
            k_bytes = _download_zip_csv_bytes(client, k_url)
            if k_bytes is None:
                missing_kline_months += 1
                continue
            k_df, z_drop = parse_kline_csv_bytes(k_bytes)
            zombies_total += z_drop
            if not k_df.empty:
                kline_parts.append(k_df)

            f_url = f"{BASE_URL}/fundingRate/{raw_symbol}/{raw_symbol}-fundingRate-{ym}.zip"
            f_bytes = _download_zip_csv_bytes(client, f_url)
            if f_bytes is not None:
                funding_parts.append(f_bytes)

            p_url = f"{BASE_URL}/premiumIndexKlines/{raw_symbol}/{interval}/{raw_symbol}-{interval}-{ym}.zip"
            p_bytes = _download_zip_csv_bytes(client, p_url)
            if p_bytes is not None:
                p_df = parse_premium_csv_bytes(p_bytes)
                if not p_df.empty:
                    prem_parts.append(p_df)

    if not kline_parts:
        return pd.DataFrame(), {
            "raw_symbol": raw_symbol,
            "symbol": binance_to_dashboard_symbol(raw_symbol),
            "rows": 0,
            "zombie_rows_dropped": zombies_total,
            "missing_kline_months": missing_kline_months,
        }

    klines_df = (
        pd.concat(kline_parts, ignore_index=True)
        .drop_duplicates(subset=["timestamp"], keep="last")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    # Concatenate raw funding rows across month boundaries BEFORE aggregating so
    # month-end (D+2 00:00) midnight settlements map cleanly back to the prior month's last day!
    raw_funding_rows: list[pd.DataFrame] = []
    for f_bytes in funding_parts:
        tmp = _read_csv_with_schema(f_bytes, FUNDING_COLUMNS)
        if not tmp.empty:
            raw_funding_rows.append(tmp)
    if raw_funding_rows:
        combined_funding = pd.concat(raw_funding_rows, ignore_index=True)
        combined_bytes = combined_funding.to_csv(index=False).encode("utf-8")
        funding_df = parse_funding_csv_bytes(combined_bytes)
    else:
        funding_df = pd.DataFrame(columns=["timestamp", "funding_1d", "fwd_funding_1d"])

    premium_df = (
        pd.concat(prem_parts, ignore_index=True)
        .drop_duplicates(subset=["timestamp"], keep="last")
        .sort_values("timestamp")
        .reset_index(drop=True)
        if prem_parts
        else pd.DataFrame(columns=["timestamp", "basis_close"])
    )

    frame = assemble_symbol_frame(klines_df, funding_df, premium_df, raw_symbol)
    meta = {
        "raw_symbol": raw_symbol,
        "symbol": binance_to_dashboard_symbol(raw_symbol),
        "rows": int(len(frame)),
        "first_date": frame["timestamp"].min().strftime("%Y-%m-%d"),
        "last_date": frame["timestamp"].max().strftime("%Y-%m-%d"),
        "zombie_rows_dropped": zombies_total,
        "missing_kline_months": missing_kline_months,
        "funding_coverage_pct": round(float(frame["funding_1d"].notna().mean() * 100.0), 2),
        "fwd_funding_coverage_pct": round(float(frame["fwd_funding_1d"].notna().mean() * 100.0), 2),
        "basis_coverage_pct": round(float(frame["basis_close"].notna().mean() * 100.0), 2),
    }
    return frame, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Binance Vision USD-M perp panel.")
    parser.add_argument("--start", default="2021-01", help="Start month YYYY-MM.")
    parser.add_argument("--end", default="2026-11", help="End month YYYY-MM.")
    parser.add_argument("--interval", default="1d", choices=["1d", "4h"], help="Kline interval.")
    parser.add_argument("--max-workers", type=int, default=12, help="Concurrent symbol workers.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output artifacts directory.")
    parser.add_argument("--symbols", default="", help="Optional comma-separated raw symbols override.")
    args = parser.parse_args()

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()] if args.symbols else list(UNIVERSE_56)
    months = _month_range(args.start, args.end)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Fetching {len(symbols)} symbols x {len(months)} months ({args.start}..{args.end}, {args.interval})...")
    frames: list[pd.DataFrame] = []
    manifest_symbols: list[dict[str, Any]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futs = {pool.submit(fetch_symbol, sym, months, args.interval): sym for sym in symbols}
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            sym = futs[fut]
            try:
                frame, meta = fut.result()
                manifest_symbols.append(meta)
                if not frame.empty:
                    frames.append(frame)
                print(
                    f"[{idx:02d}/{len(symbols):02d}] {sym:<10} rows={meta['rows']:>4} "
                    f"zombies={meta['zombie_rows_dropped']:>3} "
                    f"span={meta.get('first_date', '-')}..{meta.get('last_date', '-')}",
                    flush=True,
                )
            except Exception as exc:
                manifest_symbols.append({"raw_symbol": sym, "rows": 0, "error": str(exc)})
                print(f"[{idx:02d}/{len(symbols):02d}] {sym:<10} ERROR: {exc}", flush=True)

    if not frames:
        raise RuntimeError("No data fetched from data.binance.vision.")

    panel = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["timestamp", "symbol"], kind="mergesort")
        .reset_index(drop=True)
    )
    parquet_path = args.out_dir / f"panel_{args.interval}.parquet"
    panel.to_parquet(parquet_path, index=False)

    manifest = {
        "source": "data.binance.vision/futures/um/monthly",
        "start": args.start,
        "end": args.end,
        "interval": args.interval,
        "symbol_count": len(frames),
        "total_rows": int(len(panel)),
        "total_zombies_dropped": int(sum(m.get("zombie_rows_dropped", 0) for m in manifest_symbols)),
        "date_min": panel["timestamp"].min().strftime("%Y-%m-%d"),
        "date_max": panel["timestamp"].max().strftime("%Y-%m-%d"),
        "symbols": sorted(manifest_symbols, key=lambda m: m["raw_symbol"]),
    }
    manifest_path = args.out_dir / f"panel_{args.interval}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"\nSaved panel -> {parquet_path} ({len(panel):,} rows, {len(frames)} symbols)")
    print(f"Saved manifest -> {manifest_path} (zombies dropped: {manifest['total_zombies_dropped']})")


if __name__ == "__main__":
    main()
