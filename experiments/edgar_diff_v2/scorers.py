"""Lexical scores for edgar_diff_v2: the v1 replica and the full-text year-over-year signal."""

from __future__ import annotations

import datetime
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from experiments.edgar_diff_v1.fetch_data import (
    MAX_FULL_TEXT_CHARS,
    _parse_acceptance_et,
    build_same_form_pairs,
    map_acceptance_to_effective_date,
)
from experiments.edgar_diff_v1.scorers import score_lexical
from experiments.edgar_diff_v2.fetch_data import MAX_WORKERS, MIN_CLEAN_CHARS, StageTiming
from src.research.progress import sweep_progress

MIN_PEERS = 30
PEER_WINDOW_DAYS = 365
YOY_MIN_DAYS = 350
YOY_MAX_DAYS = 380
YOY_TARGET_DAYS = 365

# lexical component -> column suffix
COMPONENTS: dict[str, str] = {"lex_tfidf_dist": "tfidf", "lex_risk_word_delta": "risk"}


def _filed_key(filing: dict[str, Any]) -> tuple[str, str]:
    return str(filing["filing_date"]), str(filing.get("acceptance_dt") or "")


def match_year_ago(current: dict[str, Any], candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Same-form filing whose reportDate is nearest one year earlier, within 350-380 days.

    Only filings already filed before `current` qualify, so a late filing cannot leak back.
    """
    if not current.get("report_date"):
        return None
    report = datetime.date.fromisoformat(current["report_date"])
    matches: list[tuple[int, tuple[str, str], dict[str, Any]]] = []
    for cand in candidates:
        if cand["form"] != current["form"] or not cand.get("report_date"):
            continue
        if _filed_key(cand) >= _filed_key(current):
            continue
        gap = (report - datetime.date.fromisoformat(cand["report_date"])).days
        if YOY_MIN_DAYS <= gap <= YOY_MAX_DAYS:
            matches.append((abs(gap - YOY_TARGET_DAYS), _filed_key(cand), cand))
    if not matches:
        return None
    best = min(m[0] for m in matches)
    return max((m for m in matches if m[0] == best), key=lambda m: m[1])[2]


def build_tasks(filings: pd.DataFrame) -> tuple[list[tuple[str, str, str, str]], dict[str, int]]:
    """List (accession, kind, prev_path, curr_path) comparisons and count filings without one.

    An excluded filing keeps its place in the sequence, so it is never bridged.
    """
    tasks: list[tuple[str, str, str, str]] = []
    stats = {
        "excluded_filings": int(filings["excluded"].sum()),
        "v1_comparison_excluded": 0,
        "yoy_no_match": 0,
        "yoy_comparison_excluded": 0,
    }
    for _, group in filings.groupby("symbol", sort=True):
        records = group.to_dict("records")
        for prev, curr in build_same_form_pairs(records):
            if curr["excluded"]:
                continue
            if prev["excluded"]:
                stats["v1_comparison_excluded"] += 1
                continue
            tasks.append((curr["accession"], "v1", prev["text_path"], curr["text_path"]))
        for curr in records:
            if curr["excluded"]:
                continue
            prev = match_year_ago(curr, records)
            if prev is None:
                stats["yoy_no_match"] += 1
            elif prev["excluded"]:
                stats["yoy_comparison_excluded"] += 1
            else:
                tasks.append((curr["accession"], "yoy", prev["text_path"], curr["text_path"]))
    return tasks, stats


def _read_text(path: str) -> str:
    text = Path(path).read_bytes().decode("utf-8")
    # Missing text must never look like "no change".
    if len(text) < MIN_CLEAN_CHARS:
        raise ValueError(f"Cleaned text is missing or near-empty: {path}")
    return text


def score_texts(prev_text: str, curr_text: str, max_chars: int | None) -> dict[str, float]:
    """v1 score_lexical on one pair; lengths are taken before any cut, as v1 does."""
    frame = pd.DataFrame(
        [
            {
                "prev_text": prev_text[:max_chars],
                "curr_text": curr_text[:max_chars],
                "prev_char_len": len(prev_text),
                "curr_char_len": len(curr_text),
            }
        ]
    )
    row = score_lexical(frame).iloc[0]
    return {name: float(row[name]) for name in COMPONENTS}


def _score_worker(task: tuple[str, str, str, str]) -> tuple[str, str, dict[str, float], float]:
    """Process-pool worker: score one comparison."""
    accession, kind, prev_path, curr_path = task
    t0 = time.perf_counter()
    scores = score_texts(
        _read_text(prev_path),
        _read_text(curr_path),
        MAX_FULL_TEXT_CHARS if kind == "v1" else None,
    )
    return accession, kind, scores, time.perf_counter() - t0


def run_tasks(
    tasks: list[tuple[str, str, str, str]],
    artifacts_dir: Path,
    workers: int = MAX_WORKERS,
) -> tuple[dict[tuple[str, str], dict[str, float]], StageTiming]:
    """Score every comparison in a spawn-safe process pool; any error aborts the stage."""
    timing = StageTiming("score", unit="comparison")
    results: dict[tuple[str, str], dict[str, float]] = {}
    absolute = [(a, k, str(artifacts_dir / p), str(artifacts_dir / c)) for a, k, p, c in tasks]
    start = time.perf_counter()
    with sweep_progress("score comparisons", len(absolute)) as progress:
        if absolute:
            context = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=min(workers, MAX_WORKERS), mp_context=context) as pool:
                futures = [pool.submit(_score_worker, task) for task in absolute]
                try:
                    for future in as_completed(futures):
                        accession, kind, scores, seconds = future.result()
                        results[(accession, kind)] = scores
                        timing.worker_s += seconds
                        timing.n_new += 1
                        progress.update(status=kind)
                        progress.advance()
                except BaseException:
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
    timing.wall_s = time.perf_counter() - start
    return results, timing


def trailing_percentile(
    t_eff: pd.Series,
    forms: pd.Series,
    values: pd.Series,
    min_peers: int = MIN_PEERS,
) -> pd.Series:
    """Percentile of each value among same-form peers with t_eff in [own - 365d, own).

    Mid-rank of the peers only (the filing itself and same-day filings are not peers), so a
    filing's score cannot be changed by anything filed on or after its own effective date.
    """
    out = pd.Series(np.nan, index=values.index, dtype=np.float64)
    usable = t_eff.notna() & values.notna()
    window = pd.Timedelta(days=PEER_WINDOW_DAYS)
    for form in forms[usable].unique():
        idx = values.index[usable & (forms == form)]
        dates = pd.to_datetime(t_eff.loc[idx], utc=True)
        order = dates.sort_values(kind="mergesort").index
        sorted_dates = pd.DatetimeIndex(dates.loc[order]).as_unit("ns").asi8
        sorted_values = values.loc[order].to_numpy(dtype=np.float64)
        low = np.searchsorted(sorted_dates, sorted_dates - window.value, side="left")
        high = np.searchsorted(sorted_dates, sorted_dates, side="left")
        for pos, row_label in enumerate(order):
            peers = sorted_values[low[pos] : high[pos]]
            if len(peers) < max(min_peers, 1):
                continue
            own = sorted_values[pos]
            below = np.count_nonzero(peers < own)
            equal = np.count_nonzero(peers == own)
            out.loc[row_label] = (below + 0.5 * equal) / len(peers)
    return out


def effective_date(
    acceptance_dt: str,
    filing_date: str,
    trading_dates: pd.DatetimeIndex,
) -> pd.Timestamp | None:
    """v1 t_eff, but None for filings before the price calendar instead of piling up on day one."""
    accepted = _parse_acceptance_et(acceptance_dt, filing_date).date()
    if accepted < trading_dates.min().date():
        return None
    return map_acceptance_to_effective_date(acceptance_dt, filing_date, trading_dates)


def build_scores(
    filings: pd.DataFrame,
    results: dict[tuple[str, str], dict[str, float]],
    trading_dates: pd.DatetimeIndex,
    min_peers: int = MIN_PEERS,
) -> pd.DataFrame:
    """One row per filing (excluded and unmatched ones too, with NaN scores)."""
    frame = filings[["symbol", "sector", "form", "accession", "filing_date", "excluded"]].copy()
    frame["t_eff"] = pd.to_datetime(
        [
            effective_date(a, d, trading_dates)
            for a, d in zip(filings["acceptance_dt"], filings["filing_date"])
        ],
        utc=True,
    )
    for component, suffix in COMPONENTS.items():
        for kind, column in (("v1", f"breadth_{suffix}"), ("yoy", f"yoy_raw_{suffix}")):
            frame[column] = [results.get((a, kind), {}).get(component, np.nan) for a in frame["accession"]]
        frame[f"yoy_{suffix}"] = trailing_percentile(
            frame["t_eff"], frame["form"], frame[f"yoy_raw_{suffix}"], min_peers
        )
    return frame.reset_index(drop=True)


def run_scoring(
    filings: pd.DataFrame,
    trading_dates: pd.DatetimeIndex,
    artifacts_dir: Path,
    *,
    min_peers: int = MIN_PEERS,
    workers: int = MAX_WORKERS,
) -> tuple[pd.DataFrame, dict[str, int], StageTiming]:
    tasks, stats = build_tasks(filings)
    results, timing = run_tasks(tasks, artifacts_dir, workers)
    scores = build_scores(filings, results, trading_dates, min_peers)
    stats["filings"] = int(len(scores))
    stats["v1_scored"] = int(scores["breadth_tfidf"].notna().sum())
    stats["yoy_scored_raw"] = int(scores["yoy_raw_tfidf"].notna().sum())
    stats["yoy_too_few_peers"] = int((scores["yoy_raw_tfidf"].notna() & scores["yoy_tfidf"].isna()).sum())
    return scores, stats, timing
