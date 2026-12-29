"""Fail-closed EDGAR downloader, cleaner and price loader for edgar_diff_v2.

The SEC User-Agent is only ever held in the HTTP client headers: never printed, logged or written.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from experiments.edgar_diff_v1.fetch_data import (
    ALLOWED_FORMS,
    SUBMISSIONS_BASE_URL,
    RateLimiter,
    _atomic_write_bytes,
    _atomic_write_parquet,
    _get_with_backoff,
    _validate_archive_filename,
    _validate_symbol,
    clean_filing_html,
    fetch_prices,
    fetch_raw_filing_html,
    load_sec_user_agent,
)
from src.research.progress import sweep_progress

EXP_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = EXP_DIR / "artifacts"

FILINGS_START = "2018-01-01"
DATA_END = "2025-10-31"  # Nothing dated after this is ever requested (holdout starts 2025-11-01).
PRICES_START = "2019-01-02"
LIQUIDITY_END = "2019-06-28"
PANEL_START = "2019-07-01"
MIN_CLEAN_CHARS = 5_000
MIN_EARLY_SESSIONS = 100
DOWNLOAD_THREADS = 4
MAX_WORKERS = 6

FILINGS_FILE = "filings.parquet"
FAILURES_FILE = "failures.json"
PRICES_FILE = "prices_1d.parquet"
TIMINGS_FILE = "timings.json"


class FetchError(RuntimeError):
    """Raised when any filing is missing or unusable; scoring must not run."""


@dataclass
class Failure:
    symbol: str
    accession: str
    stage: str
    error: str


@dataclass
class StageTiming:
    """New (not cached) work done by one stage, so per-filing cost can be extrapolated."""

    stage: str
    n_new: int = 0
    n_cached: int = 0
    wall_s: float = 0.0
    worker_s: float = 0.0
    failures: list[Failure] = field(default_factory=list)
    unit: str = "filing"

    def describe(self) -> str:
        if not self.n_new:
            return f"{self.stage}: 0 new, {self.n_cached} cached"
        per = self.wall_s / self.n_new
        per_worker = self.worker_s / self.n_new
        return (
            f"{self.stage}: {self.n_new} new, {self.n_cached} cached, wall {self.wall_s:.1f}s "
            f"({per:.3f}s/{self.unit} wall, {per_worker:.3f}s/{self.unit} per worker)"
        )


def write_json(path: Path, payload: Any) -> Path:
    return _atomic_write_bytes(path, json.dumps(payload, indent=2).encode("utf-8"))


def record_timing(artifacts_dir: Path, timing: StageTiming) -> None:
    """Keep the timing of the latest run that did new work; a fully cached rerun must not erase it."""
    path = artifacts_dir / TIMINGS_FILE
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if timing.n_new or timing.stage not in data:
        data[timing.stage] = {
            "n_new": timing.n_new,
            "n_cached": timing.n_cached,
            "wall_s": round(timing.wall_s, 3),
            "worker_s": round(timing.worker_s, 3),
        }
    write_json(path, data)


def make_client() -> httpx.Client:
    user_agent = load_sec_user_agent()
    try:
        return httpx.Client(
            headers={"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"},
            timeout=30.0,
            follow_redirects=True,
        )
    except Exception as exc:
        # Header encoding errors quote the value, so drop the original exception entirely.
        raise ValueError(f"Could not build SEC client ({type(exc).__name__}); check SEC_USER_AGENT") from None


def _safe_error(exc: Exception) -> str:
    """Exception type plus HTTP status only, so no request header can reach a log or file."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return f"{type(exc).__name__}" + (f" HTTP {status}" if status is not None else "")


def load_json_cached(client: httpx.Client, limiter: RateLimiter, url: str, path: Path) -> Any:
    if path.exists() and path.stat().st_size > 0:
        return json.loads(path.read_text(encoding="utf-8"))
    resp = _get_with_backoff(client, url, limiter)
    data = resp.json()  # Parse before caching so an error page is never cached.
    _atomic_write_bytes(path, resp.content)
    return data


def extract_filings(block: dict[str, Any], cik10: str) -> list[dict[str, Any]]:
    """Parse one columnar submissions block, keeping reportDate (v1's parser drops it)."""
    forms = block.get("form", [])
    n = len(forms)

    def column(name: str) -> list[Any]:
        values = block.get(name) or []
        if len(values) != n and name in ("accessionNumber", "filingDate"):
            raise ValueError(f"Malformed submissions block for CIK {cik10}: column {name}")
        return list(values) + [""] * (n - len(values))

    accessions = column("accessionNumber")
    filing_dates = column("filingDate")
    report_dates = column("reportDate")
    accepted = column("acceptanceDateTime")
    documents = column("primaryDocument")
    return [
        {
            "cik": cik10,
            "accession": str(accessions[i]).strip(),
            "accession_nodash": str(accessions[i]).strip().replace("-", ""),
            "form": str(forms[i]).strip().upper(),
            "filing_date": str(filing_dates[i]).strip(),
            "report_date": str(report_dates[i] or "").strip(),
            "acceptance_dt": str(accepted[i] or "").strip(),
            "primary_document": str(documents[i] or "").strip(),
        }
        for i in range(n)
    ]


def fetch_submissions(
    client: httpx.Client,
    limiter: RateLimiter,
    cik10: str,
    start: str,
    end: str,
    artifacts_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return (main submissions JSON, every filing dated in [start, end], archive pages included)."""
    sub_dir = artifacts_dir / "submissions"
    main = load_json_cached(
        client, limiter, f"{SUBMISSIONS_BASE_URL}/CIK{cik10}.json", sub_dir / f"CIK{cik10}.json"
    )
    root = main["filings"]
    rows = extract_filings(root["recent"], cik10)
    for arch in root.get("files", []):
        arch_from = str(arch.get("filingFrom", ""))
        arch_to = str(arch.get("filingTo", ""))
        # A page with unknown bounds is fetched rather than skipped.
        if (arch_to and arch_to < start) or (arch_from and arch_from > end):
            continue
        name = _validate_archive_filename(str(arch.get("name", "")))
        page = load_json_cached(client, limiter, f"{SUBMISSIONS_BASE_URL}/{name}", sub_dir / name)
        rows.extend(extract_filings(page, cik10))

    unique = {r["accession"]: r for r in rows if start <= r["filing_date"] <= end}
    ordered = sorted(unique.values(), key=lambda r: (r["filing_date"], r["acceptance_dt"], r["form"]))
    return main, ordered


def load_excluded(path: Path | None) -> dict[str, str]:
    """Read excluded_filings.csv (accession, reason). A missing file means nothing is excluded."""
    if path is None or not path.exists():
        return {}
    frame = pd.read_csv(path, dtype=str).fillna("")
    if not {"accession", "reason"} <= set(frame.columns):
        raise ValueError(f"{path} must have columns: accession, reason")
    if (frame["reason"].str.strip() == "").any():
        raise ValueError(f"{path}: every excluded filing needs a reason")
    return {a.strip(): r.strip() for a, r in zip(frame["accession"], frame["reason"])}


def raw_path(artifacts_dir: Path, symbol: str, accession_nodash: str) -> Path:
    return artifacts_dir / "raw_filings" / symbol / f"{accession_nodash}.html"


def clean_relpath(symbol: str, accession_nodash: str) -> str:
    return f"clean_text/{symbol}/{accession_nodash}.txt"


def download_filings(
    client: httpx.Client,
    limiter: RateLimiter,
    filings: list[dict[str, Any]],
    artifacts_dir: Path,
    workers: int = DOWNLOAD_THREADS,
) -> StageTiming:
    """Download raw HTML for every filing with a small thread pool sharing one rate limiter."""
    timing = StageTiming("download")
    for f in filings:
        if not FILINGS_START <= f["filing_date"] <= DATA_END:
            raise ValueError(f"Refusing to request filing dated {f['filing_date']} outside the allowed window")

    def cached(f: dict[str, Any]) -> bool:
        path = raw_path(artifacts_dir, f["symbol"], f["accession_nodash"])
        return path.exists() and path.stat().st_size > 0

    def fetch_one(f: dict[str, Any]) -> float:
        t0 = time.perf_counter()
        if not f["primary_document"]:
            raise ValueError("no primary document")
        fetch_raw_filing_html(client, limiter, f["symbol"], f, artifacts_dir)
        return time.perf_counter() - t0

    with sweep_progress("download filings", len(filings)) as progress:
        pending = [f for f in filings if not cached(f)]
        timing.n_cached = len(filings) - len(pending)
        progress.advance(timing.n_cached, counted=False)
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(fetch_one, f): f for f in pending}
            try:
                for future in as_completed(futures):
                    f = futures[future]
                    try:
                        timing.worker_s += future.result()
                        timing.n_new += 1
                    except Exception as exc:
                        timing.failures.append(
                            Failure(f["symbol"], f["accession"], "download", _safe_error(exc))
                        )
                    progress.update(status=f["symbol"])
                    progress.advance()
            except BaseException:
                # Without this, Ctrl-C waits for every queued item to finish.
                pool.shutdown(wait=False, cancel_futures=True)
                raise
        timing.wall_s = time.perf_counter() - start
    return timing


def _clean_worker(task: tuple[str, str]) -> tuple[int, float]:
    """Process-pool worker: raw HTML -> cleaned text file. Returns (n_chars, seconds)."""
    raw_file, out_file = task
    t0 = time.perf_counter()
    html = Path(raw_file).read_text(encoding="utf-8", errors="replace")
    text = "\n\n".join(clean_filing_html(html))
    # Bytes, not text mode: Windows newline translation would change the scored characters.
    _atomic_write_bytes(Path(out_file), text.encode("utf-8"))
    return len(text), time.perf_counter() - t0


def clean_filings(
    filings: list[dict[str, Any]],
    artifacts_dir: Path,
    workers: int = MAX_WORKERS,
) -> tuple[StageTiming, dict[str, int]]:
    """Clean every downloaded filing; returns timing and {accession: cleaned character count}."""
    timing = StageTiming("clean")
    n_chars: dict[str, int] = {}
    pending: list[tuple[dict[str, Any], tuple[str, str]]] = []
    for f in filings:
        raw = raw_path(artifacts_dir, f["symbol"], f["accession_nodash"])
        out = artifacts_dir / clean_relpath(f["symbol"], f["accession_nodash"])
        if out.exists() and out.stat().st_mtime >= raw.stat().st_mtime:
            n_chars[f["accession"]] = len(out.read_bytes().decode("utf-8"))
        else:
            pending.append((f, (str(raw), str(out))))
    timing.n_cached = len(n_chars)

    with sweep_progress("clean filings", len(filings)) as progress:
        progress.advance(timing.n_cached, counted=False)
        start = time.perf_counter()
        if pending:
            context = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=min(workers, MAX_WORKERS), mp_context=context) as pool:
                futures = {pool.submit(_clean_worker, task): f for f, task in pending}
                try:
                    for future in as_completed(futures):
                        f = futures[future]
                        try:
                            n_chars[f["accession"]], seconds = future.result()
                            timing.worker_s += seconds
                            timing.n_new += 1
                        except Exception as exc:
                            timing.failures.append(
                                Failure(f["symbol"], f["accession"], "clean", type(exc).__name__)
                            )
                        progress.update(status=f["symbol"])
                        progress.advance()
                except BaseException:
                    # Without this, Ctrl-C waits for every queued item to finish.
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
        timing.wall_s = time.perf_counter() - start

    for f in filings:
        chars = n_chars.get(f["accession"])
        if chars is not None and chars < MIN_CLEAN_CHARS:
            # Drop it from the cache so a rerun downloads it again; keep the page for inspection.
            raw = raw_path(artifacts_dir, f["symbol"], f["accession_nodash"])
            os.replace(raw, raw.with_suffix(".near_empty"))
            (artifacts_dir / clean_relpath(f["symbol"], f["accession_nodash"])).unlink()
            timing.failures.append(
                Failure(f["symbol"], f["accession"], "near_empty", f"{chars} chars < {MIN_CLEAN_CHARS}")
            )
    return timing, n_chars


def check_price_coverage(prices: pd.DataFrame, symbols: list[str]) -> None:
    """v1 fetch_prices silently drops tickers with no data, so verify every symbol is present."""
    ts = pd.to_datetime(prices["timestamp"], utc=True)
    if ts.max() > pd.Timestamp(DATA_END, tz="UTC") or ts.min() < pd.Timestamp(PRICES_START, tz="UTC"):
        raise FetchError(f"Price panel spans {ts.min().date()}..{ts.max().date()}, outside the allowed window")
    early = prices.loc[ts <= pd.Timestamp(LIQUIDITY_END, tz="UTC")]
    counts = early.groupby("symbol").size()
    short = [s for s in symbols if counts.get(s, 0) < MIN_EARLY_SESSIONS]
    if short:
        raise FetchError(f"Prices missing or truncated for {len(short)} symbol(s): {', '.join(short)}")
    last = ts.groupby(prices["symbol"]).max()
    ended = {s: str(t.date()) for s, t in last.items() if t < ts.max()}
    if ended:
        print(f"Note: price history ends early for {ended}")


def load_prices(symbols: list[str], artifacts_dir: Path) -> pd.DataFrame:
    """Return the cached price panel when it covers exactly these symbols, else download it."""
    path = artifacts_dir / PRICES_FILE
    if path.exists():
        cached = pd.read_parquet(path)
        if set(cached["symbol"]) == set(symbols):
            check_price_coverage(cached, symbols)
            return cached
    prices = fetch_prices(symbols, start=PRICES_START, end=DATA_END, out_path=path)
    try:
        check_price_coverage(prices, symbols)
    except FetchError:
        path.unlink(missing_ok=True)  # Do not let a partial download be reused.
        raise
    return prices


def _report_failures(failures: list[Failure], artifacts_dir: Path) -> None:
    write_json(artifacts_dir / FAILURES_FILE, [f.__dict__ for f in failures])
    print(f"{len(failures)} failure(s); nothing will be scored:")
    for f in failures:
        print(f"  {f.symbol} {f.accession or '-'} [{f.stage}] {f.error}")


def run_fetch(
    companies: pd.DataFrame,
    artifacts_dir: Path,
    excluded_path: Path | None,
    workers: int = MAX_WORKERS,
) -> pd.DataFrame:
    """Fetch prices and filings for `companies` (symbol, cik, sector); raise FetchError on any gap."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    filings_path = artifacts_dir / FILINGS_FILE
    # A stale filings table must never survive a failed or interrupted fetch.
    filings_path.unlink(missing_ok=True)
    excluded = load_excluded(excluded_path)
    symbols = [_validate_symbol(s) for s in companies["symbol"]]
    load_prices(symbols, artifacts_dir)

    limiter = RateLimiter(min_interval=0.14)
    filings: list[dict[str, Any]] = []
    failures: list[Failure] = []
    with make_client() as client:
        with sweep_progress("submissions", len(companies)) as progress:
            for rec in companies.itertuples(index=False):
                symbol = _validate_symbol(rec.symbol)
                try:
                    _, rows = fetch_submissions(
                        client, limiter, f"{int(rec.cik):010d}", FILINGS_START, DATA_END, artifacts_dir
                    )
                    rows = [r for r in rows if r["form"] in ALLOWED_FORMS]
                    if not rows:
                        failures.append(Failure(symbol, "", "submissions", "no 10-K/10-Q found"))
                    filings.extend({**r, "symbol": symbol, "sector": rec.sector} for r in rows)
                except Exception as exc:
                    failures.append(Failure(symbol, "", "submissions", _safe_error(exc)))
                progress.update(status=symbol)
                progress.advance()

        for f in filings:
            f["excluded"] = f["accession"] in excluded
        unused = set(excluded) - {f["accession"] for f in filings}
        if unused:
            print(f"Warning: excluded accessions matching no filing: {sorted(unused)}")
        wanted = [f for f in filings if not f["excluded"]]
        download = download_filings(client, limiter, wanted, artifacts_dir)

    failures.extend(download.failures)
    failed = {f.accession for f in download.failures}
    clean, n_chars = clean_filings([f for f in wanted if f["accession"] not in failed], artifacts_dir, workers)
    failures.extend(clean.failures)
    for timing in (download, clean):
        record_timing(artifacts_dir, timing)
        print(timing.describe())

    if failures:
        _report_failures(failures, artifacts_dir)
        raise FetchError(
            f"{len(failures)} filing failure(s); see {artifacts_dir / FAILURES_FILE}. "
            "Fix and rerun, or commit excluded_filings.csv (accession, reason)."
        )
    (artifacts_dir / FAILURES_FILE).unlink(missing_ok=True)

    frame = pd.DataFrame(filings)
    frame["n_chars"] = [n_chars.get(a, 0) for a in frame["accession"]]
    frame["text_path"] = [
        "" if ex else clean_relpath(s, a)
        for s, a, ex in zip(frame["symbol"], frame["accession_nodash"], frame["excluded"])
    ]
    frame = frame.sort_values(["filing_date", "symbol", "form"], kind="mergesort").reset_index(drop=True)
    _atomic_write_parquet(frame, filings_path)
    print(f"Saved {len(frame)} filings ({int(frame['excluded'].sum())} excluded) -> {filings_path}")
    return frame


def default_workers() -> int:
    return max(1, min(MAX_WORKERS, (os.cpu_count() or 2) - 1))
