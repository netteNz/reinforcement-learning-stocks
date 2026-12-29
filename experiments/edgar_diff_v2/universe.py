"""Point-in-time seeded draw of 150 small/mid caps (no information after 2019-06-30 screens a name).

Known limit: ticker, exchange and SIC are today's values, because only companies that still have
a ticker can be priced. That is survivorship bias; see HYPOTHESIS.md.
"""

from __future__ import annotations

import json
import os
import random
import statistics
import time
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from experiments.edgar_diff_v1.fetch_data import RateLimiter, fetch_company_tickers
from experiments.edgar_diff_v1.universe import UNIVERSE_25
from experiments.edgar_diff_v2.fetch_data import (
    LIQUIDITY_END,
    MIN_EARLY_SESSIONS,
    PRICES_START,
    fetch_submissions,
    load_json_cached,
    make_client,
    write_json,
)
from src.research.progress import sweep_progress

SEED = 20261228
TARGET_SIZE = 150
MAX_PER_SECTOR = 37  # Strictly below 25% of the 150 slots.
FLOAT_MIN = 0.5e9
FLOAT_MAX = 10e9
MIN_DOLLAR_VOLUME = 5e6
PIT_CUTOFF = "2019-06-30"
PIT_EARLIEST = "2018-07-01"  # The 10-K reporting a 2018-06-30 float cannot be filed earlier.
FRAMES_URL = "https://data.sec.gov/api/xbrl/frames/dei/EntityPublicFloat/USD/CY2018Q2I.json"
LISTED_EXCHANGES = frozenset({"NYSE", "NASDAQ"})
# Not operating companies: commodity pools (ETFs that file 10-Ks) and blank-check shells.
NON_OPERATING_SICS = frozenset({6221, 6770})

UNIVERSE_COLUMNS = (
    "symbol", "cik", "name", "sic", "sector", "float", "median_dollar_volume", "draw_order",
)

# (low, high, sector), first match wins, so narrow ranges come before the broad ones they sit in.
SIC_SECTORS: tuple[tuple[int, int, str], ...] = (
    (100, 999, "Consumer Staples"),
    (1300, 1399, "Energy"),
    (1000, 1499, "Materials"),
    (1500, 1799, "Industrials"),
    (2000, 2199, "Consumer Staples"),
    (2200, 2399, "Consumer Discretionary"),
    (2400, 2499, "Materials"),
    (2500, 2599, "Consumer Discretionary"),
    (2600, 2699, "Materials"),
    (2700, 2799, "Communication Services"),
    (2830, 2836, "Health Care"),
    (2840, 2844, "Consumer Staples"),
    (2800, 2899, "Materials"),
    (2900, 2999, "Energy"),
    (3000, 3099, "Materials"),
    (3100, 3199, "Consumer Discretionary"),
    (3200, 3399, "Materials"),
    (3400, 3499, "Industrials"),
    (3570, 3579, "Technology"),
    (3500, 3599, "Industrials"),
    (3600, 3699, "Technology"),
    (3710, 3719, "Consumer Discretionary"),
    (3700, 3799, "Industrials"),
    (3820, 3829, "Technology"),
    (3840, 3859, "Health Care"),
    (3800, 3899, "Industrials"),
    (3900, 3999, "Consumer Discretionary"),
    (4000, 4799, "Industrials"),
    (4800, 4899, "Communication Services"),
    (4900, 4999, "Utilities"),
    (5120, 5129, "Health Care"),
    (5140, 5149, "Consumer Staples"),
    (5000, 5199, "Industrials"),
    (5400, 5499, "Consumer Staples"),
    (5912, 5912, "Consumer Staples"),
    (5200, 5999, "Consumer Discretionary"),
    (6500, 6599, "Real Estate"),
    (6798, 6798, "Real Estate"),
    (6000, 6799, "Financials"),
    (7370, 7379, "Technology"),
    (7300, 7399, "Industrials"),
    (7800, 7819, "Communication Services"),
    (7000, 7999, "Consumer Discretionary"),
    (8000, 8099, "Health Care"),
    (8200, 8299, "Consumer Discretionary"),
    (8731, 8734, "Health Care"),
    (8700, 8799, "Industrials"),
)


def sector_from_sic(sic: Any) -> str:
    try:
        code = int(sic)
    except (TypeError, ValueError):
        return "Other"
    return next((name for low, high, name in SIC_SECTORS if low <= code <= high), "Other")


def filter_float_pool(frame: dict[str, Any]) -> list[dict[str, Any]]:
    """US filers whose reported public float is within the band."""
    pool: dict[int, dict[str, Any]] = {}
    for rec in frame["data"]:
        if not str(rec.get("loc") or "").startswith("US-"):
            continue
        value = float(rec["val"])
        if not FLOAT_MIN <= value <= FLOAT_MAX:
            continue
        pool[int(rec["cik"])] = {
            "cik": int(rec["cik"]),
            "accn": str(rec["accn"]),
            "name": str(rec.get("entityName", "")),
            "float": value,
        }
    return list(pool.values())


def shuffled_candidates(
    pool: list[dict[str, Any]],
    cik_to_symbol: dict[int, str],
    excluded_ciks: set[int],
) -> list[dict[str, Any]]:
    """Attach tickers, drop the v1 names, then shuffle once from a CIK-sorted order."""
    named = [
        {**c, "symbol": cik_to_symbol[c["cik"]]}
        for c in pool
        if c["cik"] in cik_to_symbol and c["cik"] not in excluded_ciks
    ]
    named.sort(key=lambda c: c["cik"])
    random.Random(SEED).shuffle(named)
    for order, candidate in enumerate(named, start=1):
        candidate["draw_order"] = order
    return named


def has_original_10k(filings: list[dict[str, Any]], accession: str) -> bool:
    """Point in time: the frames accession must be a 10-K already public on 2019-06-30."""
    return any(
        f["accession"] == accession and f["form"] == "10-K" and f["filing_date"] <= PIT_CUTOFF
        for f in filings
    )


def is_listed_operating_company(submissions: dict[str, Any], symbol: str) -> bool:
    try:
        if int(submissions.get("sic") or 0) in NON_OPERATING_SICS:
            return False
    except ValueError:
        pass
    tickers = [str(t).upper().replace(".", "-") for t in submissions.get("tickers") or []]
    exchanges = submissions.get("exchanges") or []
    wanted = symbol.upper().replace(".", "-")
    if wanted not in tickers or tickers.index(wanted) >= len(exchanges):
        return False
    return str(exchanges[tickers.index(wanted)] or "").upper() in LISTED_EXCHANGES


def median_dollar_volume(history: pd.DataFrame) -> tuple[float, int]:
    """Median unadjusted close x volume over 2019H1; later rows are ignored even if returned."""
    if history.empty:
        return 0.0, 0
    days = [str(pd.Timestamp(ts).date()) for ts in history.index]
    in_window = [PRICES_START <= d <= LIQUIDITY_END for d in days]
    window = history.loc[in_window, ["Close", "Volume"]].dropna()
    if window.empty:
        return 0.0, 0
    return float(statistics.median((window["Close"] * window["Volume"]).tolist())), int(len(window))


def fetch_history(symbol: str, retries: int = 3) -> pd.DataFrame:
    """2019H1 history. Empty only when Yahoo has no data; any other failure raises."""
    import yfinance as yf
    from yfinance.exceptions import YFTickerMissingError

    previous = yf.config.debug.hide_exceptions
    yf.config.debug.hide_exceptions = False  # Otherwise a rate limit looks like "no data".
    try:
        for attempt in range(retries):
            try:
                end = (pd.Timestamp(LIQUIDITY_END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
                return yf.Ticker(symbol).history(start=PRICES_START, end=end, auto_adjust=False)
            except Exception as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                no_data = isinstance(exc, YFTickerMissingError) and "status_code" not in str(exc)
                if no_data or status == 404:
                    return pd.DataFrame()
                if attempt + 1 == retries:
                    raise RuntimeError(
                        f"Price download failed for {symbol} ({type(exc).__name__}); rerun to resume"
                    ) from exc
                time.sleep(5.0 * 2**attempt)
    finally:
        yf.config.debug.hide_exceptions = previous
    raise RuntimeError("unreachable")


def draw_universe(
    candidates: list[dict[str, Any]],
    load_company: Callable[[int], tuple[dict[str, Any], list[dict[str, Any]]]],
    load_liquidity: Callable[[str], tuple[float, int]],
    *,
    target: int = TARGET_SIZE,
    max_per_sector: int = MAX_PER_SECTOR,
    on_select: Callable[[str], None] | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Walk the shuffled list until `target` names pass every filter. Raises if the list runs out."""
    selected: list[dict[str, Any]] = []
    per_sector: dict[str, int] = {}
    funnel = {"walked": 0, "pit_10k": 0, "listed_not_blank_check": 0, "liquid": 0, "sector_cap": 0}
    for cand in candidates:
        if len(selected) >= target:
            break
        funnel["walked"] += 1
        submissions, filings = load_company(cand["cik"])
        if not has_original_10k(filings, cand["accn"]):
            continue
        funnel["pit_10k"] += 1
        if not is_listed_operating_company(submissions, cand["symbol"]):
            continue
        funnel["listed_not_blank_check"] += 1
        dollar_volume, sessions = load_liquidity(cand["symbol"])
        if sessions < MIN_EARLY_SESSIONS or dollar_volume < MIN_DOLLAR_VOLUME:
            continue
        funnel["liquid"] += 1
        sector = sector_from_sic(submissions.get("sic"))
        if per_sector.get(sector, 0) >= max_per_sector:
            continue
        funnel["sector_cap"] += 1
        per_sector[sector] = per_sector.get(sector, 0) + 1
        selected.append(
            {
                "symbol": cand["symbol"],
                "cik": cand["cik"],
                "name": cand["name"],
                "sic": str(submissions.get("sic") or ""),
                "sector": sector,
                "float": cand["float"],
                "median_dollar_volume": dollar_volume,
                "draw_order": cand["draw_order"],
            }
        )
        if on_select is not None:
            on_select(cand["symbol"])
    if len(selected) < target:
        raise RuntimeError(f"Candidate list exhausted at {len(selected)}/{target}; funnel: {funnel}")
    return pd.DataFrame(selected, columns=list(UNIVERSE_COLUMNS)), funnel


def _atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def run_universe(artifacts_dir: Path, out_dir: Path) -> pd.DataFrame:
    """Draw the universe and write universe.csv and universe_funnel.csv. Never overwrites a draw."""
    universe_path = out_dir / "universe.csv"
    if universe_path.exists():
        raise FileExistsError(f"{universe_path} already exists; the universe is drawn only once")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    liquidity_path = artifacts_dir / "universe_liquidity.json"
    liquidity: dict[str, list[float]] = (
        json.loads(liquidity_path.read_text(encoding="utf-8")) if liquidity_path.exists() else {}
    )
    limiter = RateLimiter(min_interval=0.14)

    with make_client() as client:
        frame = load_json_cached(client, limiter, FRAMES_URL, artifacts_dir / "frames_float_cy2018q2.json")
        ticker_cik = fetch_company_tickers(client, limiter, artifacts_dir)
        cik_to_symbol: dict[int, str] = {}
        for symbol, cik10 in ticker_cik.items():
            cik_to_symbol.setdefault(int(cik10), symbol)  # First listed ticker per company.
        pool = filter_float_pool(frame)
        v1_ciks = {int(ticker_cik[s]) for s in UNIVERSE_25 if s in ticker_cik}
        candidates = shuffled_candidates(pool, cik_to_symbol, v1_ciks)

        def load_company(cik: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
            return fetch_submissions(client, limiter, f"{cik:010d}", PIT_EARLIEST, PIT_CUTOFF, artifacts_dir)

        def load_liquidity(symbol: str) -> tuple[float, int]:
            if symbol not in liquidity:
                liquidity[symbol] = list(median_dollar_volume(fetch_history(symbol)))
                write_json(liquidity_path, liquidity)
            value, sessions = liquidity[symbol]
            return float(value), int(sessions)

        with sweep_progress("universe draw", TARGET_SIZE) as progress:

            def on_select(symbol: str) -> None:
                progress.update(status=symbol)
                progress.advance()

            universe, walk_funnel = draw_universe(candidates, load_company, load_liquidity, on_select=on_select)

    funnel = {
        "frames_records": len(frame["data"]),
        "us_float_band": len(pool),
        "with_ticker_not_v1": len(candidates),
        **walk_funnel,
    }
    _atomic_write_csv(
        pd.DataFrame({"stage": list(funnel), "count": list(funnel.values())}),
        out_dir / "universe_funnel.csv",
    )
    _atomic_write_csv(universe, universe_path)
    print(f"Funnel: {funnel}")
    print(f"Wrote {len(universe)} companies -> {universe_path}")
    return universe
