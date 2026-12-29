"""Fail-closed Binance Vision 4h downloader and panel build for crypto_carry_4h_v1.

    python -m experiments.crypto_carry_4h_v1.fetch_data

The archive is listed first; every listed zip in 2021-01..2025-10 must then download and parse,
or the run stops and no panel is written. Raw zips and the listing are cached, so a rerun
resumes. Zips are checked by their CRC (fetching .CHECKSUM files would double the requests).

Small check (the result is marked partial and run_sweep.py refuses it):
    ... --symbols BTCUSDT,ETHUSDT --start 2025-08 --end 2025-10 --out-dir <temp dir>
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import quote

import httpx
import pandas as pd

from experiments.crypto_carry_4h_v1 import panel as pnl
from experiments.crypto_carry_v1.fetch_data import FUNDING_COLUMNS as CSV_FUNDING_COLUMNS
from experiments.crypto_carry_v1.fetch_data import KLINE_COLUMNS, _read_csv_with_schema
from src.research.progress import sweep_progress

EXP_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = EXP_DIR / "artifacts"
EXCLUDED_PATH = EXP_DIR / "excluded_symbols.csv"
LIST_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
FILE_URL = "https://data.binance.vision"
ROOT_PREFIX = "data/futures/um/monthly"
USER_AGENT = "rl-stocks-research/1.0"

START_MONTH = "2021-01"
END_MONTH = "2025-10"  # Nothing later is ever downloaded: the holdout starts 2025-11-01.
DATA_END = pd.Timestamp("2025-11-01", tz="UTC")
DATASETS = ("klines", "fundingRate", "premiumIndexKlines")
WORKERS = 14
ATTEMPTS = 5

PANEL_FILE = "panel.parquet"
MANIFEST_FILE = "manifest.json"
LISTING_FILE = "listing.json"

# {symbol: {dataset: [months]}}
Inventory = dict[str, dict[str, list[str]]]


class FetchError(RuntimeError):
    """A listed file is missing or unusable; no panel may be built."""


@dataclass(frozen=True)
class ArchiveFile:
    dataset: str
    symbol: str
    month: str

    @property
    def key(self) -> str:
        symbol = self.symbol
        if self.dataset == "fundingRate":
            return f"{ROOT_PREFIX}/fundingRate/{symbol}/{symbol}-fundingRate-{self.month}.zip"
        return f"{ROOT_PREFIX}/{self.dataset}/{symbol}/4h/{symbol}-4h-{self.month}.zip"

    def cache_path(self, out_dir: Path) -> Path:
        safe = quote(self.symbol, safe="")  # One symbol is non-ASCII.
        return out_dir / "raw" / self.dataset / safe / f"{self.month}.zip"


def _retry(label: str, action: Callable[[], Any], sleep: Callable[[float], None] = time.sleep) -> Any:
    for attempt in range(ATTEMPTS):
        try:
            return action()
        except (httpx.HTTPError, zipfile.BadZipFile, ET.ParseError) as exc:
            if attempt == ATTEMPTS - 1:
                raise FetchError(f"{label} failed after {ATTEMPTS} attempts: {type(exc).__name__}: {exc}") from exc
            sleep(0.5 * (2**attempt))
    raise AssertionError("unreachable")


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def make_client() -> httpx.Client:
    return httpx.Client(
        timeout=30.0,
        headers={"User-Agent": USER_AGENT},
        limits=httpx.Limits(max_connections=WORKERS + 2, max_keepalive_connections=WORKERS + 2),
    )


def list_prefix(client: httpx.Client, prefix: str) -> tuple[list[str], list[str]]:
    """(object keys, sub-prefixes) directly under `prefix`, following every page."""
    keys: list[str] = []
    prefixes: list[str] = []
    marker = ""
    while True:

        def page() -> ET.Element:
            resp = client.get(LIST_URL, params={"delimiter": "/", "prefix": prefix, "marker": marker})
            resp.raise_for_status()
            return ET.fromstring(resp.content)

        root = _retry(f"listing {prefix}", page)
        ns = root.tag[: root.tag.index("}") + 1] if root.tag.startswith("{") else ""
        page_keys = [e.findtext(f"{ns}Key") or "" for e in root.findall(f"{ns}Contents")]
        page_prefixes = [e.findtext(f"{ns}Prefix") or "" for e in root.findall(f"{ns}CommonPrefixes")]
        keys.extend(page_keys)
        prefixes.extend(page_prefixes)
        if root.findtext(f"{ns}IsTruncated") != "true":
            return keys, prefixes
        next_marker = root.findtext(f"{ns}NextMarker") or max(page_keys + page_prefixes, default="")
        if next_marker <= marker:
            raise FetchError(f"Listing of {prefix} did not advance past {marker!r}")
        marker = next_marker


def is_usdt_perp(symbol: str) -> bool:
    """Dated delivery contracts carry '_'; settled old listings do not end in USDT."""
    return symbol.endswith("USDT") and "_" not in symbol


def list_months(client: httpx.Client, symbol: str, dataset: str, start: str, end: str) -> list[str]:
    folder = f"{ROOT_PREFIX}/{dataset}/{symbol}/" + ("" if dataset == "fundingRate" else "4h/")
    keys, _ = list_prefix(client, folder)
    months = (re.search(r"-(\d{4}-\d{2})\.zip$", key) for key in keys)
    return sorted({m.group(1) for m in months if m and start <= m.group(1) <= end})


def build_listing(
    client: httpx.Client, start: str, end: str, symbols: list[str] | None
) -> Inventory:
    """Months available per symbol and dataset, for symbols with at least one kline month."""
    _, prefixes = list_prefix(client, f"{ROOT_PREFIX}/klines/")
    available = sorted(s for s in (p.rstrip("/").rsplit("/", 1)[-1] for p in prefixes) if is_usdt_perp(s))
    if symbols is not None:
        unknown = sorted(set(symbols) - set(available))
        if unknown:
            raise FetchError(f"Not in the archive listing: {', '.join(unknown)}")
        available = sorted(symbols)

    def one(symbol: str) -> dict[str, list[str]]:
        klines = list_months(client, symbol, "klines", start, end)
        if not klines:
            return {}
        others = {d: list_months(client, symbol, d, start, end) for d in DATASETS[1:]}
        return {"klines": klines, **others}

    inventory: Inventory = {}
    with sweep_progress("list archive", len(available)) as progress:
        for symbol, months in _run_pool(one, available):
            if months:
                inventory[symbol] = months
            progress.update(status=symbol)
            progress.advance()
    if not inventory:
        raise FetchError("The listing has no files in the requested range")
    return dict(sorted(inventory.items()))


def _run_pool(work: Callable[[Any], Any], items: Iterable[Any]) -> Iterable[tuple[Any, Any]]:
    """Yield (item, result) as they finish; the first failure or Ctrl-C cancels the rest."""
    pool = ThreadPoolExecutor(max_workers=WORKERS)
    try:
        futures = {pool.submit(work, item): item for item in items}
        for future in as_completed(futures):
            yield futures[future], future.result()
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def load_listing(
    client: httpx.Client, out_dir: Path, start: str, end: str, symbols: list[str] | None
) -> Inventory:
    """Reuse the saved listing so an interrupted run resumes against the same inventory."""
    path = out_dir / LISTING_FILE
    scope = {"start": start, "end": end, "symbols": sorted(symbols) if symbols is not None else None}
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["scope"] == scope:
            print(f"Reusing saved listing from {path} (delete it to list again)")
            return saved["inventory"]
    inventory = build_listing(client, start, end, symbols)
    atomic_write_bytes(path, json.dumps({"scope": scope, "inventory": inventory}).encode("utf-8"))
    return inventory


def read_zip(content: bytes) -> bytes:
    """The single CSV inside an archive zip; BadZipFile if damaged."""
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        names = zf.namelist()
        if len(names) != 1:
            raise zipfile.BadZipFile(f"expected one member, found {len(names)}")
        data = zf.read(names[0])  # Raises BadZipFile on a CRC mismatch.
    if not data.strip():
        raise zipfile.BadZipFile("empty CSV member")
    return data


def download_one(client: httpx.Client, item: ArchiveFile, out_dir: Path) -> None:
    def fetch() -> None:
        resp = client.get(f"{FILE_URL}/{quote(item.key)}")
        resp.raise_for_status()  # A listed file that 404s is a failure too.
        read_zip(resp.content)
        atomic_write_bytes(item.cache_path(out_dir), resp.content)

    _retry(item.key, fetch)


def archive_files(inventory: Inventory) -> list[ArchiveFile]:
    """Every file to download: all kline months, plus funding and premium months that have klines."""
    files: list[ArchiveFile] = []
    for symbol, months in inventory.items():
        klines = set(months["klines"])
        for dataset in DATASETS:
            files.extend(ArchiveFile(dataset, symbol, m) for m in months[dataset] if m in klines)
    if any(f.month > END_MONTH for f in files):
        raise FetchError(f"Refusing to request months after {END_MONTH}")
    return files


def missing_months(inventory: Inventory) -> dict[str, dict[str, list[str]]]:
    """Months listed for klines but not for funding or premium."""
    out: dict[str, dict[str, list[str]]] = {}
    for symbol, months in inventory.items():
        gaps = {d: sorted(set(months["klines"]) - set(months[d])) for d in DATASETS[1:]}
        gaps = {d: m for d, m in gaps.items() if m}
        if gaps:
            out[symbol] = gaps
    return out


def download_all(client: httpx.Client, files: list[ArchiveFile], out_dir: Path) -> tuple[int, float]:
    """Download what is not cached; returns (files downloaded, seconds)."""
    pending = [f for f in files if not f.cache_path(out_dir).exists()]
    start = time.perf_counter()
    with sweep_progress("download files", len(files)) as progress:
        progress.advance(len(files) - len(pending), counted=False)
        for item, _ in _run_pool(lambda f: download_one(client, f, out_dir), pending):
            progress.update(status=item.symbol)
            progress.advance()
    return len(pending), time.perf_counter() - start


def _numeric(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"missing columns {missing}")
    out = frame[list(columns)].apply(pd.to_numeric, errors="raise")
    if out.isna().any().any():
        raise ValueError("blank values")
    return out


def _times(values: pd.Series, month: str, tolerance: pd.Timedelta) -> pd.Series:
    """Epoch-ms column as UTC, checked to lie in the file's month (catches unit or file mix-ups)."""
    times = pd.to_datetime(values.astype("int64"), unit="ms", utc=True).dt.as_unit("ns")
    first = pd.Timestamp(f"{month}-01", tz="UTC")
    end = first + pd.offsets.MonthBegin(1)
    if len(times) and (times.min() < first - tolerance or times.max() >= end + tolerance):
        raise ValueError(f"timestamps outside {month}")
    return times


def parse_bars(raw: bytes, month: str) -> pd.DataFrame:
    """Traded 4h bars; frozen zero-volume (zombie) bars are dropped, as in v1."""
    frame = _numeric(_read_csv_with_schema(raw, KLINE_COLUMNS), pnl.BAR_COLUMNS)
    times = _times(frame["open_time"], month, pd.Timedelta(0))
    if (times != times.dt.floor("4h")).any():
        raise ValueError("open_time is not on a 4h boundary")
    frame["open_time"] = times
    traded = (frame["quote_volume"] > 0) & (frame["count"] > 0) & (frame["close"] > 0)
    return frame.loc[traded]


def parse_premium(raw: bytes, month: str) -> pd.DataFrame:
    frame = _numeric(_read_csv_with_schema(raw, KLINE_COLUMNS), pnl.PREMIUM_COLUMNS)
    frame["open_time"] = _times(frame["open_time"], month, pd.Timedelta(0))
    return frame


def parse_funding(raw: bytes, month: str) -> pd.DataFrame:
    """Settlements with `time` rounded to the hour (calc_time has a few ms of jitter)."""
    frame = _numeric(_read_csv_with_schema(raw, CSV_FUNDING_COLUMNS), tuple(CSV_FUNDING_COLUMNS))
    if (frame["funding_interval_hours"] <= 0).any():
        raise ValueError("non-positive funding interval")
    times = _times(frame["calc_time"], month, pd.Timedelta(minutes=30)).dt.round("1h")
    return pd.DataFrame(
        {"time": times, "interval_hours": frame["funding_interval_hours"], "rate": frame["last_funding_rate"]}
    )


PARSERS: dict[str, Callable[[bytes, str], pd.DataFrame]] = {
    "klines": parse_bars,
    "fundingRate": parse_funding,
    "premiumIndexKlines": parse_premium,
}
_EMPTY_COLUMNS = {
    "klines": pnl.BAR_COLUMNS,
    "fundingRate": pnl.FUNDING_COLUMNS,
    "premiumIndexKlines": pnl.PREMIUM_COLUMNS,
}


def load_cached(item: ArchiveFile, out_dir: Path) -> pd.DataFrame:
    path = item.cache_path(out_dir)
    try:
        return PARSERS[item.dataset](read_zip(path.read_bytes()), item.month)
    except (zipfile.BadZipFile, ValueError) as exc:
        path.unlink(missing_ok=True)  # The next run downloads it again.
        raise FetchError(f"{item.key} did not parse: {exc}") from exc


def _concat(parts: list[pd.DataFrame], dataset: str) -> pd.DataFrame:
    parts = [p for p in parts if not p.empty]
    if parts:
        return pd.concat(parts, ignore_index=True)
    return pd.DataFrame(columns=list(_EMPTY_COLUMNS[dataset]))


def build_from_cache(files: list[ArchiveFile], out_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    by_symbol: dict[str, list[ArchiveFile]] = {}
    for item in files:
        by_symbol.setdefault(item.symbol, []).append(item)
    frames: list[pd.DataFrame] = []
    coins: dict[str, Any] = {}
    with sweep_progress("build panel", len(by_symbol)) as progress:
        for symbol, items in by_symbol.items():
            progress.update(status=symbol)
            parsed: dict[str, list[pd.DataFrame]] = {d: [] for d in DATASETS}
            for item in items:
                parsed[item.dataset].append(load_cached(item, out_dir))
            bars, funding, premium = (_concat(parsed[d], d) for d in DATASETS)
            days = pnl.build_symbol_days(symbol, bars, premium, funding, DATA_END)
            if not days.empty:
                frames.append(days)
            coins[symbol] = {
                "rows": int(len(days)),
                "first_bar": str(bars["open_time"].min()) if len(bars) else None,
                "last_bar": str(bars["open_time"].max()) if len(bars) else None,
            }
            progress.advance()
    if not frames:
        raise FetchError("No traded bars in any downloaded file")
    return pnl.sort_panel(frames), coins


def load_excluded(path: Path = EXCLUDED_PATH) -> dict[str, str]:
    frame = pd.read_csv(path, dtype=str, encoding="utf-8").fillna("")
    if list(frame.columns) != ["symbol", "reason"]:
        raise ValueError(f"{path} must have columns: symbol,reason")
    if (frame["reason"].str.strip() == "").any():
        raise ValueError(f"{path}: every excluded symbol needs a reason")
    return dict(zip(frame["symbol"].str.strip(), frame["reason"]))


def _sha256(path: Path, *, text: bool = False) -> str:
    data = path.read_bytes()
    if text:  # Git may rewrite line endings on checkout.
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def input_hashes() -> dict[str, str]:
    return {p.name: _sha256(p, text=True) for p in (EXCLUDED_PATH, Path(pnl.__file__), Path(__file__))}


def check_manifest(artifacts_dir: Path) -> dict[str, Any]:
    """Raise unless the panel is the full-scope build of the current code and exclusion list."""
    manifest_path = artifacts_dir / MANIFEST_FILE
    panel_path = artifacts_dir / PANEL_FILE
    if not manifest_path.exists() or not panel_path.exists():
        raise FetchError(f"No complete panel in {artifacts_dir}; run fetch_data first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("full_scope") is not True:
        raise FetchError("The panel is a partial build; run fetch_data without --symbols/--start/--end")
    if manifest.get("input_sha256") != input_hashes():
        raise FetchError("fetch_data.py, panel.py or excluded_symbols.csv changed; rerun fetch_data")
    if manifest.get("panel_sha256") != _sha256(panel_path):
        raise FetchError("panel.parquet does not match its manifest; rerun fetch_data")
    return manifest


def run_fetch(
    out_dir: Path,
    start: str = START_MONTH,
    end: str = END_MONTH,
    symbols: list[str] | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    if not (START_MONTH <= start <= end <= END_MONTH):
        raise ValueError(f"Months must satisfy {START_MONTH} <= start <= end <= {END_MONTH}")
    out_dir.mkdir(parents=True, exist_ok=True)
    # A failed or interrupted run must not leave an older panel behind.
    (out_dir / MANIFEST_FILE).unlink(missing_ok=True)
    (out_dir / PANEL_FILE).unlink(missing_ok=True)
    excluded = load_excluded()

    owned = client is None
    client = client or make_client()
    try:
        listing = load_listing(client, out_dir, start, end, symbols)
        inventory = {s: m for s, m in listing.items() if s not in excluded}
        files = archive_files(inventory)
        n_new, seconds = download_all(client, files, out_dir)
    finally:
        if owned:
            client.close()

    build_start = time.perf_counter()
    panel, coins = build_from_cache(files, out_dir)
    build_seconds = time.perf_counter() - build_start
    tmp = out_dir / (PANEL_FILE + ".tmp")
    panel.to_parquet(tmp, index=False)
    os.replace(tmp, out_dir / PANEL_FILE)

    manifest: dict[str, Any] = {
        "full_scope": symbols is None and start == START_MONTH and end == END_MONTH,
        "start": start,
        "end": end,
        "n_symbols_listed": len(listing),
        "excluded_in_listing": sorted(set(listing) & set(excluded)),
        "n_symbols": len(inventory),
        "n_files": {d: sum(f.dataset == d for f in files) for d in DATASETS},
        "n_downloaded": n_new,
        "download_seconds": round(seconds, 2),
        "build_seconds": round(build_seconds, 2),
        "rows": int(len(panel)),
        "missing_months": missing_months(inventory),
        "coins": coins,
        "input_sha256": input_hashes(),
        "panel_sha256": _sha256(out_dir / PANEL_FILE),
    }
    atomic_write_bytes(out_dir / MANIFEST_FILE, json.dumps(manifest, indent=1).encode("utf-8"))
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download Binance Vision 4h data and build the daily panel.")
    parser.add_argument("--symbols", default=None, help="Small checks only: comma-separated raw symbols.")
    parser.add_argument("--start", default=START_MONTH, help=f"YYYY-MM, not before {START_MONTH}.")
    parser.add_argument("--end", default=END_MONTH, help=f"YYYY-MM, not after {END_MONTH}.")
    parser.add_argument("--out-dir", type=Path, default=ARTIFACTS_DIR)
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")  # cp1252 consoles, non-ASCII symbol.
    args = build_parser().parse_args(argv)
    symbols = None
    if args.symbols is not None:
        symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    try:
        for value in (args.start, args.end):
            if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", value):
                raise ValueError(f"Bad month {value!r}; use YYYY-MM")
        if symbols == []:
            raise ValueError("--symbols is empty")
        manifest = run_fetch(args.out_dir.resolve(), args.start, args.end, symbols)
    except KeyboardInterrupt:
        print("Interrupted; rerun the same command to resume.", file=sys.stderr)
        return 130
    except (FetchError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    rate = manifest["n_downloaded"] / manifest["download_seconds"] if manifest["download_seconds"] else 0.0
    print(
        f"Saved {manifest['rows']:,} rows, {manifest['n_symbols']} symbols -> {args.out_dir / PANEL_FILE}\n"
        f"Files {manifest['n_files']}; downloaded {manifest['n_downloaded']} in "
        f"{manifest['download_seconds']}s ({rate:.1f}/s); build {manifest['build_seconds']}s\n"
        f"Symbols with months missing funding or premium: {len(manifest['missing_months'])} "
        f"(listed in {MANIFEST_FILE}); full scope: {manifest['full_scope']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
