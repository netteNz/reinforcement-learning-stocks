"""Score the Hyperliquid forward paper log. Reads the log, never writes it.

Rules are frozen in `experiments/hyperliquid_carry_v1/FORWARD_TEST.md`.

Executable P&L (main result): book i is entered at its logged marks at `prices_at_utc` (t_i) and held
until the next usable book (t_{i+1}). Weights are the logged target weights (BTC hedge included) and
are held constant in between: weight drift is ignored, as in the backtest. The last book is open.

Model P&L (comparison): the same weights and costs on the backtest's timing, Hyperliquid
close(D) -> close(D+1) with funding in (D+1 00:00, D+2 00:00].

Every held coin needs both prices and every hourly funding stamp; anything missing raises.

Usage:
    python scripts/score_paper_log.py
    python scripts/score_paper_log.py --paper-log tmp/paper.jsonl --hl-candle-cache tmp/candles.parquet
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experiments.hyperliquid_carry_v1.cross_venue_check import COSTS
from experiments.hyperliquid_carry_v1.fetch_data import _RateLimiter, fetch_funding_history
from experiments.hyperliquid_carry_v1.spec import HL_PANEL_PATH
from scripts.live_carry_snapshot import (
    DEFAULT_HL_CANDLE_CACHE,
    DEFAULT_PAPER_LOG,
    DEFAULT_TRIAL,
    PAPER_RULE_VERSION,
    load_seed_hl_candles,
)

ONE_DAY = pd.Timedelta(days=1)
ONE_HOUR = pd.Timedelta(hours=1)
LATE_AFTER = ONE_DAY
MAX_AGE = pd.Timedelta(hours=48)
MIN_PERIODS_FOR_SHARPE = 30
STOP_DRAWDOWN = -0.25
STOP_COST = "19bp"
_FUNDING_COLS = ["coin", "hour", "funding_rate"]

# hl_coin -> hourly funding rate indexed by UTC hour stamp
Funding = Mapping[str, pd.Series]
FetchFunding = Callable[[str, int, int], list[dict[str, Any]]]


@dataclass(frozen=True)
class Book:
    as_of: pd.Timestamp  # open time of the signal bar D
    prices_at: pd.Timestamp
    weights: dict[str, float]
    marks: dict[str, float]
    coins: dict[str, str]  # dashboard symbol -> Hyperliquid API coin name
    late: bool


# --- Book selection ------------------------------------------------------------------------------


def read_paper_log(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    entries: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_bytes().split(b"\n"), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Corrupt paper log {path} at line {line_no}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"Corrupt paper log {path} at line {line_no}: not a JSON object")
        entries.append(obj)
    return entries


def _to_book(entry: dict[str, Any], as_of: pd.Timestamp, prices_at: pd.Timestamp, age: pd.Timedelta) -> Book:
    weights: dict[str, float] = {}
    for pos in entry["positions"]:
        w = float(pos["target_weight"])
        if not math.isfinite(w):
            raise ValueError(f"Non-finite weight for {pos['symbol']} in book {entry['as_of_utc']}")
        if w != 0.0:
            weights[str(pos["symbol"])] = w
    marks: dict[str, float] = {}
    coins: dict[str, str] = {}
    for sym, meta in entry["hl_marks"].items():
        mark = float(meta["mark_px"])
        if math.isfinite(mark) and mark > 0.0:  # a bad mark counts as missing
            marks[sym] = mark
            coins[sym] = str(meta["hl_coin"])
    return Book(as_of, prices_at, weights, marks, coins, late=age > LATE_AFTER)


def select_usable_books(
    entries: list[dict[str, Any]],
    trial_name: str = DEFAULT_TRIAL,
    rule_version: str = PAPER_RULE_VERSION,
) -> tuple[list[Book], list[tuple[str, str]]]:
    """Return usable books in `as_of` order and `(label, reason)` for every excluded entry."""
    excluded: list[tuple[str, str]] = []
    candidates: list[tuple[str, Book]] = []
    seen: set[pd.Timestamp] = set()
    for entry in entries:
        label = (
            f"{entry.get('as_of_utc', '?')} {entry.get('trial_name', '?')} "
            f"{entry.get('rule_version') or 'v1'}"
        )
        if entry.get("trial_name") != trial_name:
            excluded.append((label, "different trial"))
        elif entry.get("rule_version") != rule_version:
            excluded.append((label, f"rule_version is not {rule_version}"))
        elif entry.get("eligibility_verified") is not True:
            excluded.append((label, "eligibility not verified"))
        elif not entry.get("prices_at_utc"):
            excluded.append((label, "no prices_at_utc"))
        elif not entry.get("hl_marks"):
            excluded.append((label, "no hl_marks"))
        else:
            as_of = pd.Timestamp(entry["as_of_utc"])
            prices_at = pd.Timestamp(entry["prices_at_utc"])
            age = prices_at - (as_of + ONE_DAY)
            hours = age.total_seconds() / 3600.0
            if age < pd.Timedelta(0):
                excluded.append((label, f"priced before the bar closed ({hours:.1f}h)"))
            elif age > MAX_AGE:
                excluded.append((label, f"priced {hours:.1f}h after the close (limit 48h)"))
            elif as_of in seen:
                excluded.append((label, "duplicate book date"))
            else:
                seen.add(as_of)
                candidates.append((label, _to_book(entry, as_of, prices_at, age)))

    # Walk newest first so that a backfilled older book is dropped, not the books logged on time.
    books: list[Book] = []
    earliest_later: pd.Timestamp | None = None
    for label, book in sorted(candidates, key=lambda c: c[1].as_of, reverse=True):
        if earliest_later is not None and book.prices_at >= earliest_later:
            excluded.append((label, "out of order: priced at or after a later book"))
            continue
        earliest_later = book.prices_at
        books.append(book)
    return books[::-1], excluded


def missed_days(books: list[Book]) -> list[pd.Timestamp]:
    if len(books) < 2:
        return []
    have = {b.as_of for b in books}
    return [d for d in pd.date_range(books[0].as_of, books[-1].as_of, freq="D") if d not in have]


# --- P&L maths (no I/O) --------------------------------------------------------------------------


def hour_stamps(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """Whole UTC hours h with start < h <= end."""
    first = start.floor("h") + ONE_HOUR
    last = end.floor("h")
    if first > last:
        return pd.DatetimeIndex([], tz="UTC")
    return pd.date_range(first, last, freq="h")


def model_window(book: Book) -> tuple[pd.Timestamp, pd.Timestamp]:
    return book.as_of + ONE_DAY, book.as_of + 2 * ONE_DAY


def turnover(prev_weights: Mapping[str, float], weights: Mapping[str, float]) -> float:
    return sum(abs(weights.get(s, 0.0) - prev_weights.get(s, 0.0)) for s in set(prev_weights) | set(weights))


def _funding_pnl(
    weights: Mapping[str, float],
    coins: Mapping[str, str],
    funding: Funding,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> float:
    """sum(w_i * sum of hourly rates); a positive value is paid by the book."""
    stamps = hour_stamps(start, end)
    total = 0.0
    gaps: list[str] = []
    for sym, w in weights.items():
        coin = coins[sym]
        series = funding.get(coin, pd.Series(dtype=float))
        rates = series.reindex(stamps) if len(series) else pd.Series(np.nan, index=stamps)
        missing = stamps[~np.isfinite(rates.to_numpy(dtype=float))]
        if len(missing):
            shown = ", ".join(h.strftime("%Y-%m-%dT%H") for h in missing[:5])
            gaps.append(f"{coin}: {len(missing)} hour(s) [{shown}{', ...' if len(missing) > 5 else ''}]")
        else:
            total += w * float(rates.sum())
    if gaps:
        raise ValueError(f"Missing Hyperliquid funding for {start} .. {end}: {'; '.join(gaps)}")
    return total


def executable_period(book: Book, next_book: Book, funding: Funding) -> tuple[float, float]:
    """Return `(price return, funding paid)` for holding `book` until `next_book` was priced."""
    missing = sorted(s for s in book.weights if s not in book.marks or s not in next_book.marks)
    if missing:
        raise ValueError(
            f"Missing Hyperliquid mark for {', '.join(missing)} between books "
            f"{book.as_of:%Y-%m-%d} and {next_book.as_of:%Y-%m-%d}"
        )
    price = sum(w * (next_book.marks[s] / book.marks[s] - 1.0) for s, w in book.weights.items())
    paid = _funding_pnl(book.weights, book.coins, funding, book.prices_at, next_book.prices_at)
    return price, paid


def model_period(
    book: Book,
    closes: Mapping[tuple[str, pd.Timestamp], float],
    funding: Funding,
    now_utc: pd.Timestamp,
) -> tuple[float, float] | None:
    """Backtest timing for the same book, or None while bar D+1 is still open."""
    next_day = book.as_of + ONE_DAY
    if now_utc < next_day + ONE_DAY:
        return None
    missing = sorted(
        s for s in book.weights if (s, book.as_of) not in closes or (s, next_day) not in closes
    )
    if missing:
        raise ValueError(
            f"Missing Hyperliquid daily close for {', '.join(missing)} on "
            f"{book.as_of:%Y-%m-%d}/{next_day:%Y-%m-%d}"
        )
    price = sum(w * (closes[(s, next_day)] / closes[(s, book.as_of)] - 1.0) for s, w in book.weights.items())
    paid = _funding_pnl(book.weights, book.coins, funding, *model_window(book))
    return price, paid


def close_lookup(candles: pd.DataFrame) -> dict[tuple[str, pd.Timestamp], float]:
    """Index daily closes by `(symbol, bar open time)`."""
    if candles.empty:
        return {}
    ts = pd.to_datetime(candles["timestamp"], utc=True)
    return {
        (str(s), t): float(c)
        for s, t, c in zip(candles["symbol"], ts, candles["close"])
        if math.isfinite(float(c)) and float(c) > 0.0
    }


def score_books(
    books: list[Book],
    candles: pd.DataFrame,
    funding: Funding,
    now_utc: pd.Timestamp,
) -> pd.DataFrame:
    """One row per closed period (book i -> book i+1). The final book stays open."""
    closes = close_lookup(candles)
    rows: list[dict[str, Any]] = []
    prev_weights: dict[str, float] = {}
    for book, nxt in zip(books, books[1:]):
        price, paid = executable_period(book, nxt, funding)
        traded = turnover(prev_weights, book.weights)
        model = model_period(book, closes, funding, now_utc)
        gap_days = int((nxt.as_of - book.as_of) / ONE_DAY) - 1
        row: dict[str, Any] = {
            "as_of": book.as_of,
            "next_as_of": nxt.as_of,
            "t_start": book.prices_at,
            "t_end": nxt.prices_at,
            "holding_hours": (nxt.prices_at - book.prices_at).total_seconds() / 3600.0,
            "late": book.late,
            "missed_days": gap_days,
            "turnover": traded,
            "price_ret": price,
            "funding_paid": paid,
        }
        for label, (fee, spread) in COSTS.items():
            cost = traded * (fee + spread) / 10_000.0
            row[f"cost_{label}"] = cost
            row[f"net_{label}"] = price - paid - cost
            row[f"model_net_{label}"] = None if model is None else model[0] - model[1] - cost
        # Over a missed day the two returns cover different spans, so no delay cost is defined.
        row["delay_cost"] = (
            None if model is None or gap_days else (price - paid) - (model[0] - model[1])
        )
        rows.append(row)
        prev_weights = book.weights
    frame = pd.DataFrame(rows)
    for label in COSTS:
        if not frame.empty:
            frame[f"equity_{label}"] = np.cumprod(1.0 + frame[f"net_{label}"].to_numpy(dtype=float))
    return frame


def max_drawdown(returns: np.ndarray) -> float:
    """Worst peak-to-trough, counting the starting equity of 1.0 as a peak."""
    equity = np.concatenate([[1.0], np.cumprod(1.0 + returns)])
    return float(np.min(equity / np.maximum.accumulate(equity) - 1.0))


def annualised_sharpe(returns: np.ndarray, holding_days: np.ndarray) -> float | None:
    """Sharpe for unequal holding times, assuming mean and variance both scale with time held."""
    if len(returns) < 2 or not np.all(holding_days > 0.0):
        return None
    mu = returns.sum() / holding_days.sum()
    var = float(np.sum((returns - mu * holding_days) ** 2 / holding_days)) / (len(returns) - 1)
    return float(mu / math.sqrt(var) * math.sqrt(365.0)) if var > 1e-18 else None


# --- Funding cache -------------------------------------------------------------------------------


def needed_funding_hours(books: list[Book], now_utc: pd.Timestamp) -> dict[str, pd.DatetimeIndex]:
    """Hour stamps per Hyperliquid coin required by the executable and model windows."""
    needed: dict[str, pd.DatetimeIndex] = {}
    for book, nxt in zip(books, books[1:]):
        stamps = hour_stamps(book.prices_at, nxt.prices_at)
        start, end = model_window(book)
        if now_utc >= end:
            stamps = stamps.union(hour_stamps(start, end))
        for sym in book.weights:
            coin = book.coins.get(sym)
            if coin is None:
                raise ValueError(f"Missing Hyperliquid mark for {sym} in book {book.as_of:%Y-%m-%d}")
            needed[coin] = needed[coin].union(stamps) if coin in needed else stamps
    return needed


def _load_funding_cache(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=_FUNDING_COLS).astype({"hour": "datetime64[ns, UTC]", "funding_rate": float})
    df = pd.read_parquet(path)
    df["hour"] = pd.to_datetime(df["hour"], utc=True)
    return df[_FUNDING_COLS]


def _write_atomic(path: Path, write: Callable[[Path], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def update_funding_cache(
    needed: Mapping[str, pd.DatetimeIndex],
    cache_path: Path,
    fetch: FetchFunding,
) -> dict[str, pd.Series]:
    """Fetch only the hours not cached yet, saving after each coin, and return rates per coin."""
    cache = _load_funding_cache(cache_path)
    for coin, stamps in sorted(needed.items()):
        have = pd.DatetimeIndex(cache.loc[cache["coin"] == coin, "hour"])
        missing = stamps.difference(have)
        if not len(missing):
            continue
        # One request range per contiguous run of missing hours.
        run_id = (missing.to_series().diff() != ONE_HOUR).cumsum()
        rows: list[dict[str, Any]] = []
        for _, run in missing.to_series().groupby(run_id):
            # Stamps can land a few ms after the hour, so ask slightly beyond both ends.
            start_ms = int(run.iloc[0].timestamp() * 1000) - 60_000
            end_ms = int(run.iloc[-1].timestamp() * 1000) + 600_000
            for rec in fetch(coin, start_ms, end_ms):
                rate = float(rec["fundingRate"])
                if math.isfinite(rate):
                    hour = pd.Timestamp(int(rec["time"]), unit="ms", tz="UTC").round("h")
                    rows.append({"coin": coin, "hour": hour, "funding_rate": rate})
        if not rows:
            continue  # the completeness check reports the gap
        fresh = pd.DataFrame(rows, columns=_FUNDING_COLS)
        cache = fresh if cache.empty else pd.concat([cache, fresh], ignore_index=True)
        cache = cache.drop_duplicates(subset=["coin", "hour"], keep="last").sort_values(["coin", "hour"])
        _write_atomic(cache_path, lambda tmp: cache.to_parquet(tmp, index=False))
    return {
        str(coin): grp.set_index("hour")["funding_rate"].astype(float)
        for coin, grp in cache.groupby("coin")
    }


def _live_funding_fetcher(client: httpx.Client) -> FetchFunding:
    limiter = _RateLimiter()

    def _fetch(coin: str, start_ms: int, end_ms: int) -> list[dict[str, Any]]:
        return fetch_funding_history(client, coin, start_ms, end_ms, limiter=limiter)

    return _fetch


# --- Report --------------------------------------------------------------------------------------


def _fmt(value: Any) -> str:
    return "     n/a" if value is None or pd.isna(value) else f"{float(value):+8.4f}"


def print_report(scores: pd.DataFrame, open_book: Book) -> None:
    print(
        f"\n{'Book':<11}{'Next':<11}{'Hours':>6} {'Turn':>5} {'Price':>8} {'FundPaid':>8} "
        f"{'Net10':>8} {'Net19':>8} {'Model10':>8} {'Delay':>8}  Flags"
    )
    for r in scores.itertuples(index=False):
        flags = ("LATE " if r.late else "") + (f"MISSED={r.missed_days}" if r.missed_days else "")
        print(
            f"{r.as_of:%Y-%m-%d} {r.next_as_of:%Y-%m-%d} {r.holding_hours:6.1f} {r.turnover:5.2f} "
            f"{_fmt(r.price_ret)} {_fmt(r.funding_paid)} {_fmt(r.net_10bp)} {_fmt(r.net_19bp)} "
            f"{_fmt(r.model_net_10bp)} {_fmt(r.delay_cost)}  {flags}"
        )
    print(f"{open_book.as_of:%Y-%m-%d} open: not scored until the next usable book")

    n = len(scores)
    days = scores["holding_hours"].to_numpy(dtype=float) / 24.0
    print(f"\nScored periods: {n} | holding time {scores['holding_hours'].sum():.1f}h")
    drawdowns: dict[str, float] = {}
    for label in COSTS:
        net = scores[f"net_{label}"].to_numpy(dtype=float)
        drawdowns[label] = max_drawdown(net)
        print(
            f"  {label}: cumulative net {float(np.prod(1.0 + net) - 1.0):+.4f} | "
            f"max drawdown {drawdowns[label]:+.4f}"
        )
        if n >= MIN_PERIODS_FOR_SHARPE:
            sharpe = annualised_sharpe(net, days)
            if sharpe is not None:
                print(f"  {label}: annualised Sharpe {sharpe:+.2f} (time-weighted; NOT decisive)")
    delay = scores["delay_cost"].dropna()
    if len(delay):
        print(
            f"Delay cost (executable - model, {len(delay)} periods without a missed day): "
            f"total {float(delay.sum()):+.4f}, mean {float(delay.mean()):+.5f}"
        )
    if drawdowns[STOP_COST] <= STOP_DRAWDOWN + 1e-12:
        bar = "!" * 70
        print(
            f"\n{bar}\nSTOP: executable drawdown at {STOP_COST} is {drawdowns[STOP_COST]:+.2%} "
            f"(limit {STOP_DRAWDOWN:.0%}). Stop the forward test.\n{bar}"
        )


def run(
    *,
    paper_log: Path,
    candle_cache: Path,
    seed_path: Path,
    funding_cache: Path,
    scores_csv: Path,
    trial_name: str = DEFAULT_TRIAL,
    fetch: FetchFunding | None = None,
    now_utc: pd.Timestamp | None = None,
) -> pd.DataFrame | None:
    """Score the log, print the report and write the CSV. None if nothing can be scored yet."""
    now = now_utc if now_utc is not None else pd.Timestamp.now(tz="UTC")
    books, excluded = select_usable_books(read_paper_log(paper_log), trial_name)
    print(f"\n=== Forward paper test ({trial_name}, {PAPER_RULE_VERSION}) ===")
    print(f"Usable books: {len(books)} | excluded: {len(excluded)}")
    for label, reason in excluded:
        print(f"  excluded {label}: {reason}")
    for book in books:
        if book.late:
            print(f"  late (>24h after close, still used): {book.as_of:%Y-%m-%d}")
    gaps = missed_days(books)
    if gaps:
        print(f"Missed days ({len(gaps)}): {', '.join(d.strftime('%Y-%m-%d') for d in gaps)}")
    if len(books) < 2:
        print("Fewer than two usable books: nothing to score yet.")
        return None

    needed = needed_funding_hours(books, now)
    if fetch is None:
        with httpx.Client(
            timeout=25.0, headers={"User-Agent": "rl-stocks-research/1.0"}, follow_redirects=True
        ) as client:
            funding = update_funding_cache(needed, funding_cache, _live_funding_fetcher(client))
    else:
        funding = update_funding_cache(needed, funding_cache, fetch)

    candles = load_seed_hl_candles(seed_path=seed_path, cache_path=candle_cache, now_utc=now)
    scores = score_books(books, candles, funding, now)
    _write_atomic(scores_csv, lambda tmp: scores.to_csv(tmp, index=False))
    print_report(scores, books[-1])
    print(f"\nScores: {scores_csv}")
    return scores


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score the Hyperliquid forward paper log.")
    parser.add_argument("--trial", default=DEFAULT_TRIAL)
    parser.add_argument("--paper-log", type=Path, default=DEFAULT_PAPER_LOG)
    parser.add_argument("--hl-candle-cache", type=Path, default=DEFAULT_HL_CANDLE_CACHE)
    parser.add_argument("--hl-seed-path", type=Path, default=HL_PANEL_PATH)
    parser.add_argument("--funding-cache", type=Path, default=None, help="Default: beside the log.")
    parser.add_argument("--scores-csv", type=Path, default=None, help="Default: beside the log.")
    args = parser.parse_args(argv)
    log: Path = args.paper_log
    run(
        paper_log=log,
        candle_cache=args.hl_candle_cache,
        seed_path=args.hl_seed_path,
        funding_cache=args.funding_cache or log.with_name(f"{log.stem}_funding.parquet"),
        scores_csv=args.scores_csv or log.with_name(f"{log.stem}_scores.csv"),
        trial_name=args.trial,
    )


if __name__ == "__main__":
    main()
