"""SEC EDGAR same-form filing downloader, cleaner, diff extractor, and price loader.

Auth:
  Reads SEC_USER_AGENT from environment or gitignored repo-root .env.
  Never logs, prints, or embeds the header value in exceptions or manifests.
"""

from __future__ import annotations

import argparse
import bisect
import datetime
import json
import os
import re
import threading
import time
import warnings
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd
import yfinance as yf
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from experiments.edgar_diff_v1.universe import SECTOR_MAP, get_universe

ROOT_DIR = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_BASE_URL = "https://data.sec.gov/submissions"
ARCHIVES_BASE_URL = "https://www.sec.gov/Archives/edgar/data"

NY_TZ = ZoneInfo("America/New_York")
ALLOWED_FORMS = frozenset({"10-K", "10-Q"})
MAX_FULL_TEXT_CHARS = 40_000
MAX_FWD_CALENDAR_DAYS = 40
FWD_HORIZON_TRADING_DAYS = 21

MATERIAL_KEYWORDS: tuple[str, ...] = (
    "subpoena",
    "litigation",
    "material weakness",
    "guidance",
    "margin",
    "liquidity",
    "covenant",
    "concentration",
    "restructuring",
    "impairment",
    "supply",
    "tariff",
    "backlog",
    "resign",
    "audit",
    "debt",
    "cash flow",
    "dso",
    "regulatory",
    "cybersecurity",
    "antitrust",
    "write-down",
    "going concern",
)

# Short acronyms use word boundaries to avoid matching substrings (e.g., "handsome").
_BOUNDARY_KEYWORDS = frozenset({"dso"})
_KEYWORD_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(rf"\b{re.escape(kw)}\b", re.IGNORECASE)
    if kw in _BOUNDARY_KEYWORDS
    else re.compile(re.escape(kw), re.IGNORECASE)
    for kw in MATERIAL_KEYWORDS
)

_STRIP_TAG_NAMES = frozenset(
    {
        "script",
        "style",
        "noscript",
        "svg",
        "ix:header",
        "ix:hidden",
        "ix:references",
        "ix:resources",
        "header",
        "hidden",
    }
)
_NUMERIC_PUNCT = frozenset("$€£¥%(),.-—–+/±")
_WS_RE = re.compile(r"\s+")
_EDGE_PUNCT_RE = re.compile(r"^[\W_]+|[\W_]+$")
_BOILERPLATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^table of contents(?:\s+\d+)?$", re.IGNORECASE),
    re.compile(r"^page\s+\d+(?:\s+of\s+\d+)?$", re.IGNORECASE),
    re.compile(r"^see\s+(?:accompanying\s+)?notes\s+to\s+", re.IGNORECASE),
    re.compile(r"^indicate by check mark\b", re.IGNORECASE),
)
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._\-]+$")
_SAFE_SYMBOL_RE = re.compile(r"^[A-Z0-9.\-]{1,12}$")


def load_sec_user_agent(env_path: Path | None = None) -> str:
    """Load compliant SEC_USER_AGENT from env or .env without ever echoing its value."""
    value: str | None = None
    if env_path is None:
        raw_env = os.environ.get("SEC_USER_AGENT")
        if raw_env and raw_env.strip():
            value = raw_env.strip()
        target_env = ROOT_DIR / ".env"
    else:
        target_env = Path(env_path)

    if value is None and target_env.exists():
        for line in target_env.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.startswith("export "):
                stripped = stripped[7:].strip()
            if "=" not in stripped:
                continue
            key, raw_val = stripped.split("=", 1)
            if key.strip() != "SEC_USER_AGENT":
                continue
            candidate = raw_val.strip()
            if len(candidate) >= 2 and candidate[0] == candidate[-1] and candidate[0] in {'"', "'"}:
                candidate = candidate[1:-1].strip()
            value = candidate
            break

    # Reject missing, header-injectable, or placeholder @localhost values (SEC returns HTTP 403).
    if not value or "\r" in value or "\n" in value or "@localhost" in value.lower():
        raise ValueError(
            "SEC_USER_AGENT is missing, invalid, or contains @localhost. "
            "Set a compliant 'AppName/1.0 (contact@domain.tld)' in .env or environment."
        )
    return value


class RateLimiter:
    """Thread-safe polite rate limiter capping SEC EDGAR traffic at <= 8.0 req/s."""

    MAX_RPS = 8.0

    def __init__(self, min_interval: float = 0.14) -> None:
        # Floor interval at 0.125s so callers cannot accidentally exceed SEC's 8 req/s cap.
        self.min_interval = max(float(min_interval), 1.0 / self.MAX_RPS)
        self._lock = threading.Lock()
        self._last_ts = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            sleep_for = self.min_interval - (now - self._last_ts)
            if sleep_for > 0.0:
                time.sleep(sleep_for)
            self._last_ts = time.monotonic()


def _atomic_write_bytes(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_bytes(data)
    os.replace(tmp_path, path)
    return path


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, path)
    return path


def _get_with_backoff(
    client: httpx.Client,
    url: str,
    limiter: RateLimiter,
    max_retries: int = 5,
) -> httpx.Response:
    """GET with polite pacing and exponential backoff on 429 / 5xx / transport errors."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        limiter.wait()
        try:
            resp = client.get(url)
        except httpx.TransportError as exc:
            last_exc = exc
            time.sleep(min(1.0 * (2**attempt), 30.0))
            continue

        if resp.status_code == 429 or 500 <= resp.status_code < 600:
            backoff = min(1.0 * (2**attempt), 30.0)
            retry_after = resp.headers.get("Retry-After")
            if retry_after:
                try:
                    backoff = min(max(float(retry_after), backoff), 60.0)
                except ValueError:
                    pass
            if attempt + 1 < max_retries:
                time.sleep(backoff)
                continue
        resp.raise_for_status()
        return resp

    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"Exhausted retries fetching {url}")


def _validate_archive_filename(name: str) -> str:
    if not name or not _SAFE_NAME_RE.match(name) or Path(name).name != name or ".." in name:
        raise ValueError(f"Unsafe SEC archive filename: {name!r}")
    return name


def _validate_symbol(symbol: str) -> str:
    clean = symbol.strip().upper()
    if not _SAFE_SYMBOL_RE.match(clean):
        raise ValueError(f"Unsafe ticker symbol: {symbol!r}")
    return clean


def _validate_primary_doc(primary_doc: str) -> str:
    cleaned = primary_doc.strip().lstrip("/")
    if not cleaned or ".." in cleaned or "\\" in cleaned:
        raise ValueError(f"Unsafe primaryDocument path: {primary_doc!r}")
    return cleaned


def fetch_company_tickers(
    client: httpx.Client,
    limiter: RateLimiter,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, str]:
    """Fetch & cache SEC company_tickers.json, returning TICKER -> 10-digit CIK map."""
    cache_path = artifacts_dir / "company_tickers.json"
    if cache_path.exists() and cache_path.stat().st_size > 0:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        resp = _get_with_backoff(client, COMPANY_TICKERS_URL, limiter)
        _atomic_write_bytes(cache_path, resp.content)
        raw = resp.json()

    mapping: dict[str, str] = {}
    for entry in raw.values():
        ticker = str(entry.get("ticker", "")).strip().upper()
        cik = entry.get("cik_str")
        if ticker and cik is not None:
            mapping[ticker] = f"{int(cik):010d}"
    return mapping


def _extract_columnar_filings(
    block: dict[str, Any],
    cik10: str,
    start_date: str,
    end_date: str,
) -> list[dict[str, Any]]:
    forms = block.get("form", [])
    accessions = block.get("accessionNumber", [])
    filing_dates = block.get("filingDate", [])
    acceptance_dts = block.get("acceptanceDateTime", [])
    primary_docs = block.get("primaryDocument", [])

    rows: list[dict[str, Any]] = []
    n = min(len(forms), len(accessions), len(filing_dates), len(primary_docs))
    for i in range(n):
        form = str(forms[i]).strip().upper()
        # Exclude amendments (10-K/A, 10-Q/A) so comparisons stay strictly full periodic filings.
        if form not in ALLOWED_FORMS:
            continue
        fdate = str(filing_dates[i]).strip()
        if fdate < start_date or fdate > end_date:
            continue
        acc = str(accessions[i]).strip()
        pdoc = str(primary_docs[i]).strip()
        if not acc or not pdoc:
            continue
        adt = str(acceptance_dts[i]).strip() if i < len(acceptance_dts) and acceptance_dts[i] else None
        rows.append(
            {
                "cik": cik10,
                "accession": acc,
                "accession_nodash": acc.replace("-", ""),
                "form": form,
                "filing_date": fdate,
                "acceptance_dt": adt,
                "primary_document": pdoc,
            }
        )
    return rows


def fetch_submissions_for_cik(
    client: httpx.Client,
    limiter: RateLimiter,
    cik10: str,
    start_date: str,
    end_date: str,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> list[dict[str, Any]]:
    """Fetch & cache CIK submissions JSON plus overlapping paginated archive files."""
    sub_dir = artifacts_dir / "submissions"
    main_path = sub_dir / f"CIK{cik10}.json"
    if main_path.exists() and main_path.stat().st_size > 0:
        data = json.loads(main_path.read_text(encoding="utf-8"))
    else:
        resp = _get_with_backoff(client, f"{SUBMISSIONS_BASE_URL}/CIK{cik10}.json", limiter)
        _atomic_write_bytes(main_path, resp.content)
        data = resp.json()

    filings_root = data.get("filings", {})
    collected = _extract_columnar_filings(filings_root.get("recent", {}), cik10, start_date, end_date)

    for arch in filings_root.get("files", []):
        arch_from = str(arch.get("filingFrom", ""))
        arch_to = str(arch.get("filingTo", ""))
        if not arch_from or not arch_to:
            continue
        if arch_to < start_date or arch_from > end_date:
            continue
        arch_name = _validate_archive_filename(str(arch.get("name", "")))
        arch_path = sub_dir / arch_name
        if arch_path.exists() and arch_path.stat().st_size > 0:
            arch_data = json.loads(arch_path.read_text(encoding="utf-8"))
        else:
            resp = _get_with_backoff(client, f"{SUBMISSIONS_BASE_URL}/{arch_name}", limiter)
            _atomic_write_bytes(arch_path, resp.content)
            arch_data = resp.json()
        collected.extend(_extract_columnar_filings(arch_data, cik10, start_date, end_date))

    dedup: dict[str, dict[str, Any]] = {}
    for row in collected:
        dedup[row["accession"]] = row
    return sorted(
        dedup.values(),
        key=lambda r: (r["filing_date"], r["acceptance_dt"] or "", r["form"]),
    )


def select_recent_filings(
    filings: list[dict[str, Any]],
    max_filings: int | None,
) -> list[dict[str, Any]]:
    """Trim chronologically sorted filings to at most `max_filings`, favoring same-form pairs.

    When `max_filings >= 2`, picks the most recent `10-Q` filings first (up to `max_filings`)
    and fills any remaining slots with the most recent `10-K` filings so a 4-filing probe
    always yields >= 2 same-form diffs whenever >= 3 `10-Q`s exist.
    """
    ordered = sorted(
        [f for f in filings if str(f.get("form", "")).upper() in ALLOWED_FORMS],
        key=lambda r: (r["filing_date"], r.get("acceptance_dt") or ""),
    )
    if max_filings is None or len(ordered) <= max_filings:
        return ordered
    if max_filings <= 0:
        return []
    if max_filings == 1:
        return ordered[-1:]

    q_filings = [f for f in ordered if f["form"] == "10-Q"]
    k_filings = [f for f in ordered if f["form"] == "10-K"]
    primary, secondary = (q_filings, k_filings) if len(q_filings) >= 2 else (k_filings, q_filings)

    chosen = primary[-max_filings:]
    remaining = max_filings - len(chosen)
    if remaining > 0 and secondary:
        chosen = chosen + secondary[-remaining:]
    return sorted(chosen, key=lambda r: (r["filing_date"], r.get("acceptance_dt") or ""))


def fetch_raw_filing_html(
    client: httpx.Client,
    limiter: RateLimiter,
    symbol: str,
    filing: dict[str, Any],
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> Path:
    """Download and cache one raw filing HTML under artifacts/raw_filings/<SYMBOL>/."""
    clean_sym = _validate_symbol(symbol)
    acc_nodash = filing["accession_nodash"]
    if not _SAFE_NAME_RE.match(acc_nodash):
        raise ValueError(f"Unsafe accession_nodash: {acc_nodash!r}")

    out_path = artifacts_dir / "raw_filings" / clean_sym / f"{acc_nodash}.html"
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path

    pdoc = _validate_primary_doc(filing["primary_document"])
    cik_int = int(filing["cik"])
    url = f"{ARCHIVES_BASE_URL}/{cik_int}/{acc_nodash}/{pdoc}"
    resp = _get_with_backoff(client, url, limiter)
    _atomic_write_bytes(out_path, resp.content)
    return out_path


def _is_numeric_heavy_table(table_tag: Any) -> bool:
    text = table_tag.get_text(" ", strip=True)
    non_ws = "".join(text.split())
    if not non_ws:
        return False
    num_chars = sum(1 for ch in non_ws if ch.isdigit() or ch in _NUMERIC_PUNCT)
    return (num_chars / len(non_ws)) > 0.35


def _is_boilerplate(paragraph: str) -> bool:
    for pat in _BOILERPLATE_PATTERNS:
        if pat.search(paragraph):
            return True
    return False


def clean_filing_html(html: str) -> list[str]:
    """Strip iXBRL headers/hidden nodes, scripts, styles, and numeric tables into prose paragraphs."""
    # SEC inline-XBRL filings carry XML declarations but render as HTML; silence BeautifulSoup noise.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html, "lxml")

    # Collect tags first so decomposing parent nodes never disrupts traversal.
    strip_targets = [
        tag
        for tag in soup.find_all(True)
        if isinstance(tag.name, str)
        and (
            tag.name.lower() in _STRIP_TAG_NAMES
            or tag.name.lower().endswith(":header")
            or tag.name.lower().endswith(":hidden")
        )
    ]
    for tag in strip_targets:
        if tag.attrs is not None:
            tag.decompose()

    tables = list(soup.find_all("table"))
    for tbl in tables:
        if tbl.attrs is not None and _is_numeric_heavy_table(tbl):
            tbl.decompose()

    paragraphs: list[str] = []
    seen: set[str] = set()
    block_tags = ("p", "div", "li", "td")
    for tag in soup.find_all(block_tags):
        # Skip wrapper containers that enclose nested block elements to avoid duplication.
        if tag.find(("p", "div", "li", "table")) is not None:
            continue
        text = _WS_RE.sub(" ", tag.get_text(" ", strip=True)).strip()
        if len(text) < 40 or _is_boilerplate(text):
            continue
        norm_key = _normalize_for_match(text)
        if norm_key in seen:
            continue
        seen.add(norm_key)
        paragraphs.append(text)
    return paragraphs


def _normalize_for_match(text: str) -> str:
    collapsed = _WS_RE.sub(" ", text.lower()).strip()
    return _EDGE_PUNCT_RE.sub("", collapsed)


def _keyword_score(paragraph: str) -> int:
    return sum(1 for pat in _KEYWORD_PATTERNS if pat.search(paragraph))


def extract_same_form_diff(
    prev_paras: list[str],
    curr_paras: list[str],
    max_chars: int = 6000,
) -> dict[str, Any]:
    """Extract material added/changed paragraphs between consecutive same-form filings."""
    prev_norm = {_normalize_for_match(p) for p in prev_paras}
    added = [p for p in curr_paras if _normalize_for_match(p) not in prev_norm]

    # Sort stably: keyword-bearing paragraphs first (by distinct hit count), preserving doc order on ties.
    ranked_added = sorted(
        enumerate(added),
        key=lambda item: (-_keyword_score(item[1]), item[0]),
    )

    selected: list[str] = []
    total_len = 0
    for _, para in ranked_added:
        sep = 2 if selected else 0
        if total_len + sep + len(para) <= max_chars:
            selected.append(para)
            total_len += sep + len(para)
        elif not selected and max_chars > 0:
            # Avoid returning an empty diff when the single highest-priority paragraph exceeds max_chars.
            clipped = para[:max_chars].rsplit(" ", 1)[0].strip()
            selected.append(clipped if clipped else para[:max_chars])
            break

    prev_joined = "\n\n".join(prev_paras)
    curr_joined = "\n\n".join(curr_paras)
    return {
        "diff_text": "\n\n".join(selected),
        "prev_text": prev_joined[:MAX_FULL_TEXT_CHARS],
        "curr_text": curr_joined[:MAX_FULL_TEXT_CHARS],
        "n_added_paras": len(added),
        "n_prev_paras": len(prev_paras),
        "n_curr_paras": len(curr_paras),
        "prev_char_len": len(prev_joined),
        "curr_char_len": len(curr_joined),
    }


def build_same_form_pairs(
    filings_meta: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Pair strictly consecutive same-form filings (10-K<->10-K, 10-Q<->10-Q), ignoring amendments."""
    by_form: dict[str, list[dict[str, Any]]] = {"10-K": [], "10-Q": []}
    for item in filings_meta:
        form = str(item.get("form", "")).strip().upper()
        if form in ALLOWED_FORMS:
            by_form[form].append(item)

    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for form, group in by_form.items():
        ordered = sorted(group, key=lambda r: (r["filing_date"], r.get("acceptance_dt") or ""))
        for i in range(1, len(ordered)):
            pairs.append((ordered[i - 1], ordered[i]))

    pairs.sort(
        key=lambda p: (
            p[1]["filing_date"],
            p[1].get("acceptance_dt") or "",
            p[1]["form"],
        )
    )
    return pairs


def _parse_acceptance_et(acceptance_dt_str: str | None, filing_date_str: str) -> datetime.datetime:
    if acceptance_dt_str and str(acceptance_dt_str).strip():
        raw = str(acceptance_dt_str).strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            parsed = datetime.datetime.fromisoformat(raw)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=datetime.timezone.utc)
            return parsed.astimezone(NY_TZ)
        except ValueError:
            pass
    # Conservative fallback: treat missing acceptance timestamp as post-close (16:01 ET)
    # so the filing never becomes tradable before the close of its filing date.
    fdate = datetime.date.fromisoformat(filing_date_str[:10])
    return datetime.datetime(fdate.year, fdate.month, fdate.day, 16, 1, tzinfo=NY_TZ)


def map_acceptance_to_effective_date(
    acceptance_dt_str: str | None,
    filing_date_str: str,
    trading_dates: pd.DatetimeIndex,
) -> pd.Timestamp | None:
    """Map SEC acceptanceDateTime (ET) to the first tradable NYSE session close (t_eff).

    Zero look-ahead rule:
      - Accepted strictly before 16:00 ET on an NYSE trading day -> same session close.
      - Accepted at/after 16:00 ET or on a weekend/holiday -> strictly next NYSE session.
    """
    if len(trading_dates) == 0:
        return None
    dt_et = _parse_acceptance_et(acceptance_dt_str, filing_date_str)
    d_et = dt_et.date()

    sorted_dates = sorted({pd.Timestamp(ts).date() for ts in trading_dates})
    date_set = set(sorted_dates)

    if d_et in date_set and dt_et.time() < datetime.time(16, 0):
        return pd.Timestamp(d_et, tz="UTC")

    next_idx = bisect.bisect_right(sorted_dates, d_et)
    if next_idx >= len(sorted_dates):
        return None
    return pd.Timestamp(sorted_dates[next_idx], tz="UTC")


def _extract_ticker_ohlcv(raw: pd.DataFrame, ticker: str, single: bool) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame()
    if not isinstance(raw.columns, pd.MultiIndex):
        if not single:
            return pd.DataFrame()
        sub = raw.copy()
    else:
        lvl0 = set(raw.columns.get_level_values(0))
        if ticker in lvl0:
            sub = raw[ticker].copy()
        else:
            lvl1 = set(raw.columns.get_level_values(1))
            if ticker not in lvl1:
                return pd.DataFrame()
            sub = raw.xs(ticker, axis=1, level=1).copy()

    sub = sub.rename(columns={c: str(c).strip().lower() for c in sub.columns})
    req = ("open", "high", "low", "close", "volume")
    if any(c not in sub.columns for c in req):
        return pd.DataFrame()

    out = sub.loc[:, list(req)].dropna(subset=["close"]).copy()
    out.index = pd.to_datetime(out.index).tz_localize(None)
    out["timestamp"] = pd.to_datetime(out.index, utc=True).normalize()
    out["symbol"] = ticker.upper()
    for col in req:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    out = out.loc[out["close"] > 0.0].reset_index(drop=True)
    out["quote_volume"] = out["close"] * out["volume"].clip(lower=0.0)
    return out


def fetch_prices(
    tickers: list[str],
    start: str,
    end: str,
    out_path: Path,
) -> pd.DataFrame:
    """Download & cache auto-adjusted daily OHLCV with gap-guarded 21d forward returns."""
    clean_tickers = [_validate_symbol(t) for t in tickers]
    end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    raw = yf.download(
        clean_tickers,
        start=start,
        end=end_excl,
        auto_adjust=True,
        group_by="ticker",
        progress=False,
        threads=True,
    )

    single = len(clean_tickers) == 1
    frames = [_extract_ticker_ohlcv(raw, t, single=single) for t in clean_tickers]
    frames = [f for f in frames if not f.empty]
    if not frames:
        raise RuntimeError(f"yfinance returned no OHLCV data for {clean_tickers}")

    panel = pd.concat(frames, axis=0, ignore_index=True)
    panel = panel.sort_values(["symbol", "timestamp"], kind="mergesort").reset_index(drop=True)

    grp = panel.groupby("symbol", sort=False)
    fut_close = grp["close"].shift(-FWD_HORIZON_TRADING_DAYS)
    fut_ts = grp["timestamp"].shift(-FWD_HORIZON_TRADING_DAYS)
    # Guard against multi-week halts/delistings being stitched across a 21-bar shift.
    gap_ok = (fut_ts - panel["timestamp"]) <= pd.Timedelta(days=MAX_FWD_CALENDAR_DAYS)
    panel["fwd_return"] = ((fut_close / panel["close"]) - 1.0).where(gap_ok)

    panel = panel.sort_values(["timestamp", "symbol"], kind="mergesort").reset_index(drop=True)
    _atomic_write_parquet(panel, out_path)
    return panel


def run_fetch(
    tickers: list[str],
    start: str = "2019-07-01",
    end: str = "2026-11-30",
    max_filings: int | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
    max_chars: int = 6000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch prices, SEC filings, and build cached same-form diffs + manifest."""
    user_agent = load_sec_user_agent()
    clean_tickers = [_validate_symbol(t) for t in tickers]
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    prices_path = artifacts_dir / "prices_1d.parquet"
    diffs_path = artifacts_dir / "filing_diffs.parquet"
    manifest_path = artifacts_dir / "fetch_manifest.json"

    console = Console()
    prices_df = fetch_prices(clean_tickers, start=start, end=end, out_path=prices_path)
    trading_dates = pd.DatetimeIndex(sorted(prices_df["timestamp"].unique()))

    limiter = RateLimiter(min_interval=0.14)
    headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}
    diff_rows: list[dict[str, Any]] = []
    skipped_tickers: list[str] = []
    errors: list[dict[str, str]] = []
    total_raw_files = 0

    with httpx.Client(headers=headers, timeout=30.0, follow_redirects=True) as client:
        ticker_cik = fetch_company_tickers(client, limiter, artifacts_dir)

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
            disable=not console.is_terminal,
        ) as progress:
            task = progress.add_task("Fetching SEC filings", total=len(clean_tickers))
            for sym in clean_tickers:
                progress.update(task, description=f"EDGAR {sym}")
                cik10 = ticker_cik.get(sym) or ticker_cik.get(sym.replace(".", "-"))
                if not cik10:
                    skipped_tickers.append(sym)
                    errors.append({"symbol": sym, "stage": "cik_lookup", "error": "missing CIK"})
                    progress.advance(task)
                    continue

                try:
                    filings = fetch_submissions_for_cik(
                        client, limiter, cik10, start, end, artifacts_dir
                    )
                    filings = select_recent_filings(filings, max_filings)
                except Exception as exc:
                    errors.append({"symbol": sym, "stage": "submissions", "error": str(exc)})
                    progress.advance(task)
                    continue

                parsed_paras: dict[str, list[str]] = {}
                valid_filings: list[dict[str, Any]] = []
                for fmeta in filings:
                    try:
                        html_path = fetch_raw_filing_html(client, limiter, sym, fmeta, artifacts_dir)
                        html_text = html_path.read_text(encoding="utf-8", errors="replace")
                        parsed_paras[fmeta["accession"]] = clean_filing_html(html_text)
                        valid_filings.append(fmeta)
                        total_raw_files += 1
                    except Exception as exc:
                        errors.append(
                            {
                                "symbol": sym,
                                "stage": f"filing:{fmeta['accession']}",
                                "error": str(exc),
                            }
                        )

                pairs = build_same_form_pairs(valid_filings)
                for prev_m, curr_m in pairs:
                    t_eff = map_acceptance_to_effective_date(
                        curr_m.get("acceptance_dt"),
                        curr_m["filing_date"],
                        trading_dates,
                    )
                    diff = extract_same_form_diff(
                        parsed_paras[prev_m["accession"]],
                        parsed_paras[curr_m["accession"]],
                        max_chars=max_chars,
                    )
                    diff_rows.append(
                        {
                            "symbol": sym,
                            "sector": SECTOR_MAP.get(sym, "Unknown"),
                            "cik": cik10,
                            "form": curr_m["form"],
                            "accession": curr_m["accession"],
                            "prev_accession": prev_m["accession"],
                            "filing_date": curr_m["filing_date"],
                            "prev_filing_date": prev_m["filing_date"],
                            "acceptance_dt": curr_m.get("acceptance_dt") or "",
                            "t_eff": t_eff,
                            **diff,
                        }
                    )
                if not console.is_terminal:
                    print(f"[fetch] {sym}: filings={len(valid_filings)} pairs={len(pairs)}")
                progress.advance(task)

    diffs_df = pd.DataFrame(diff_rows)
    if not diffs_df.empty:
        diffs_df["t_eff"] = pd.to_datetime(diffs_df["t_eff"], utc=True)
        diffs_df = diffs_df.sort_values(["filing_date", "symbol", "form"], kind="mergesort").reset_index(
            drop=True
        )
    _atomic_write_parquet(diffs_df, diffs_path)

    manifest = {
        "tickers_requested": clean_tickers,
        "tickers_skipped": skipped_tickers,
        "start_date": start,
        "end_date": end,
        "max_filings": max_filings,
        "n_price_rows": int(len(prices_df)),
        "n_raw_filings_processed": int(total_raw_files),
        "n_diff_pairs": int(len(diffs_df)),
        "n_errors": int(len(errors)),
        "errors": errors[:50],
    }
    _atomic_write_bytes(manifest_path, json.dumps(manifest, indent=2).encode("utf-8"))
    return prices_df, diffs_df


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fetch SEC EDGAR diffs and daily prices for edgar_diff_v1.")
    parser.add_argument("--universe-size", type=int, default=25)
    parser.add_argument("--tickers", default=None, help="Optional comma-separated ticker override.")
    parser.add_argument("--start", default="2019-07-01")
    parser.add_argument("--end", default="2026-11-30")
    parser.add_argument("--max-filings", type=int, default=None)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    tickers = (
        [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
        if args.tickers
        else list(get_universe(args.universe_size))
    )
    prices_df, diffs_df = run_fetch(
        tickers=tickers,
        start=args.start,
        end=args.end,
        max_filings=args.max_filings,
    )
    print(f"Saved {len(prices_df)} price rows and {len(diffs_df)} diff pairs -> {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
