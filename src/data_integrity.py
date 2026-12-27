"""DuckDB-based integrity checks for the cached training-data parquet files in data/.

Mirrors the checks _validate_training_data_quality() in market_data.py runs inline on a single
loaded DataFrame (Date null/duplicate/ordering, minimum rows, NaN/inf), but runs them via DuckDB
SQL directly against every cached parquet file so a corrupted cache is caught even for a ticker
nobody has loaded recently. Also adds checks that only make sense when auditing the cache directory
as a whole: the High>=Low invariant, RawClose positivity, staleness vs. today, missing trading-day
gaps, frozen/stuck price runs, extreme single-bar moves, and RawClose consistency between a ticker's
raw and stationary cache files (verified empirically to be exact-equal on overlapping dates before
this check was written -- see reports/data_integrity_pass_*.md).

Column note: in these caches, only RawClose is a genuine dollar price. Open/High/Low/Close (and
OrigOpen/OrigHigh/OrigLow/OrigClose) are pre-normalized relative features from build_training_frame,
not price levels -- confirmed by inspection, e.g. raw-file Close does NOT satisfy Low<=Close in the
same way a literal OHLC bar would. High>=Low does hold empirically (verified: 0 violations across
sampled files) because High/Low share the same per-row reference, so it's kept as a real invariant
check; no other OHLC relational checks are used.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path
import re

import duckdb

ROOT_DIR = Path(__file__).resolve().parents[1]

# Same thresholds as market_data._validate_training_data_quality.
MIN_ROWS_DAILY = 200
MIN_ROWS_INTRADAY = 1000

# Matches the interval token produced by market_data.interval_slug() for intraday caches,
# e.g. tech_training_data_nvda_5m_stationary.parquet -> "5m".
_INTRADAY_TOKEN_RE = re.compile(r"_\d+[mh](?:_|\.parquet$)")
_TRAILING_INTERVAL_RE = re.compile(r"_(\d+[mh])$")

# Numeric DuckDB column types that isnan()/isinf() accept.
_FLOAT_TYPES = {"FLOAT", "DOUBLE", "REAL", "DECIMAL"}

STALE_DAYS_DAILY = 14
STALE_DAYS_INTRADAY = 3
MAX_TRADING_GAP_DAYS = 7
STUCK_RUN_LENGTH = 5
EXTREME_MOVE_PCT = 0.50
RAWCLOSE_TOLERANCE = 1e-6


def is_intraday_file(path: Path) -> bool:
    return bool(_INTRADAY_TOKEN_RE.search(path.name))


def discover_parquet_files(data_dir: Path, pattern: str = "tech_training_data*.parquet") -> list[Path]:
    return sorted(data_dir.glob(pattern))


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def parse_cache_filename(name: str) -> dict | None:
    """Parse a tech_training_data_{ticker}[_{interval}][_stationary].parquet filename.

    Returns {"ticker": str|None, "interval": str|None, "stationary": bool}, or None if the
    name doesn't match the cache-file convention at all.
    """
    prefix, suffix = "tech_training_data", ".parquet"
    if not name.startswith(prefix) or not name.endswith(suffix):
        return None
    core = name[len(prefix): -len(suffix)]

    stationary = core.endswith("_stationary")
    if stationary:
        core = core[: -len("_stationary")]

    interval = None
    match = _TRAILING_INTERVAL_RE.search(core)
    if match:
        interval = match.group(1)
        core = core[: -len(match.group(0))]

    ticker = core[1:] if core.startswith("_") else (core or None)
    return {"ticker": ticker, "interval": interval, "stationary": stationary}


def check_parquet_file(path: Path) -> dict:
    issues: list[str] = []
    warnings_: list[str] = []

    file_ref = str(path).replace("'", "''")
    scan = f"read_parquet('{file_ref}')"

    result: dict = {
        "file": path.name,
        "status": "PASS",
        "row_count": 0,
        "date_min": None,
        "date_max": None,
        "issues": [],
        "warnings": [],
    }

    try:
        columns = duckdb.sql(f"DESCRIBE SELECT * FROM {scan}").fetchall()
    except duckdb.Error as exc:
        result["status"] = "FAIL"
        result["issues"] = [f"could not read file: {exc}"]
        return result

    col_names = [c[0] for c in columns]
    col_types = {c[0]: c[1] for c in columns}

    if "Date" not in col_names:
        result["status"] = "FAIL"
        result["issues"] = ["missing Date column"]
        return result

    row_count, null_dates, date_min, date_max = duckdb.sql(
        f"""
        SELECT COUNT(*), COUNT(*) FILTER (WHERE Date IS NULL), MIN(Date), MAX(Date)
        FROM {scan}
        """
    ).fetchone()
    result["row_count"] = int(row_count)
    result["date_min"] = str(date_min) if date_min is not None else None
    result["date_max"] = str(date_max) if date_max is not None else None

    if row_count == 0:
        result["status"] = "FAIL"
        result["issues"] = ["file is empty"]
        return result

    if null_dates:
        issues.append(f"{null_dates} null Date value(s)")

    (duplicate_dates,) = duckdb.sql(
        f"""
        SELECT COUNT(*) FROM (
            SELECT Date FROM {scan} GROUP BY Date HAVING COUNT(*) > 1
        )
        """
    ).fetchone()
    if duplicate_dates:
        issues.append(f"{duplicate_dates} duplicate Date value(s)")

    (out_of_order,) = duckdb.sql(
        f"""
        WITH t AS (SELECT Date, row_number() OVER () AS rn FROM {scan})
        SELECT COUNT(*) FROM t a JOIN t b ON b.rn = a.rn + 1 WHERE b.Date <= a.Date
        """
    ).fetchone()
    if out_of_order:
        issues.append(f"Date not strictly increasing in row order ({out_of_order} violation(s))")

    min_rows = MIN_ROWS_INTRADAY if is_intraday_file(path) else MIN_ROWS_DAILY
    if row_count < min_rows:
        issues.append(f"insufficient rows ({row_count} < {min_rows})")

    numeric_cols = [
        name for name, dtype in col_types.items()
        if name != "Date" and any(t in dtype.upper() for t in _FLOAT_TYPES)
    ]
    if numeric_cols:
        select_parts = []
        for col in numeric_cols:
            ident = _quote_ident(col)
            # Pandas NaN round-trips through parquet as SQL NULL, not a float NaN bit pattern,
            # so both must be treated as "NaN" to match _validate_training_data_quality's pandas .isna() check.
            select_parts.append(
                f"SUM(CASE WHEN {ident} IS NULL OR isnan({ident}) THEN 1 ELSE 0 END) AS {_quote_ident(col + '__nan')}"
            )
            select_parts.append(f"SUM(CASE WHEN isinf({ident}) THEN 1 ELSE 0 END) AS {_quote_ident(col + '__inf')}")
        query = f"SELECT {', '.join(select_parts)} FROM {scan}"
        row = duckdb.sql(query).fetchone()
        counts = dict(zip([d[0] for d in duckdb.sql(query).description], row))

        nan_cols = {c: counts[f"{c}__nan"] for c in numeric_cols if counts[f"{c}__nan"]}
        inf_cols = {c: counts[f"{c}__inf"] for c in numeric_cols if counts[f"{c}__inf"]}
        if nan_cols:
            top = ", ".join(f"{c}:{n}" for c, n in sorted(nan_cols.items(), key=lambda kv: -kv[1])[:5])
            issues.append(f"NaN values in numeric columns ({top})")
        if inf_cols:
            top = ", ".join(f"{c}:{n}" for c, n in sorted(inf_cols.items(), key=lambda kv: -kv[1])[:5])
            issues.append(f"non-finite (inf) values in numeric columns ({top})")

    # High/Low share the same per-row reference even though the values aren't raw prices, so
    # High < Low is a real invariant violation, not a normalization artifact (verified empirically).
    hi_col = "High" if "High" in col_names else ("OrigHigh" if "OrigHigh" in col_names else None)
    lo_col = "Low" if "Low" in col_names else ("OrigLow" if "OrigLow" in col_names else None)
    if hi_col and lo_col:
        (hl_violations,) = duckdb.sql(
            f"SELECT COUNT(*) FROM {scan} WHERE {_quote_ident(hi_col)} < {_quote_ident(lo_col)}"
        ).fetchone()
        if hl_violations:
            issues.append(f"{hi_col} < {lo_col} in {hl_violations} row(s)")

    if "RawVolume" not in col_names:
        issues.append("missing RawVolume column (stale cache predating the Almgren-Chriss cost model — needs rebuild via refresh_ticker_caches.py)")

    if "RawClose" in col_names:
        (non_positive,) = duckdb.sql(f"SELECT COUNT(*) FROM {scan} WHERE RawClose <= 0").fetchone()
        if non_positive:
            issues.append(f"RawClose <= 0 in {non_positive} row(s)")

        (max_run,) = duckdb.sql(
            f"""
            WITH t AS (
                SELECT RawClose,
                       row_number() OVER (ORDER BY Date) - row_number() OVER (PARTITION BY RawClose ORDER BY Date) AS grp
                FROM {scan}
            )
            SELECT MAX(run_len) FROM (SELECT COUNT(*) AS run_len FROM t GROUP BY RawClose, grp)
            """
        ).fetchone()
        if max_run and max_run >= STUCK_RUN_LENGTH:
            warnings_.append(f"RawClose frozen for {max_run} consecutive rows (possible stale feed)")

        if not is_intraday_file(path):
            (n_extreme, max_move) = duckdb.sql(
                f"""
                WITH t AS (
                    SELECT RawClose / NULLIF(LAG(RawClose) OVER (ORDER BY Date), 0) - 1 AS pct_change
                    FROM {scan}
                )
                SELECT COUNT(*) FILTER (WHERE ABS(pct_change) > {EXTREME_MOVE_PCT}), MAX(ABS(pct_change))
                FROM t
                """
            ).fetchone()
            if n_extreme:
                warnings_.append(
                    f"{n_extreme} single-day RawClose move(s) exceeding {EXTREME_MOVE_PCT:.0%} (max {max_move:.1%})"
                )

    (max_gap_days,) = duckdb.sql(
        f"""
        WITH t AS (SELECT Date, LAG(Date) OVER (ORDER BY Date) AS prev_date FROM {scan})
        SELECT MAX(date_diff('day', prev_date, Date)) FROM t WHERE prev_date IS NOT NULL
        """
    ).fetchone()
    gap_threshold = 2 if is_intraday_file(path) else MAX_TRADING_GAP_DAYS
    if max_gap_days and max_gap_days > gap_threshold:
        warnings_.append(f"largest gap between consecutive rows is {max_gap_days} day(s)")

    if date_max is not None:
        days_stale = (date.today() - date_max.date()).days
        stale_threshold = STALE_DAYS_INTRADAY if is_intraday_file(path) else STALE_DAYS_DAILY
        if days_stale > stale_threshold:
            warnings_.append(f"data is {days_stale} day(s) stale (latest row {date_max.date()})")

    if is_intraday_file(path) and row_count >= 10:
        (gap_ratio,) = duckdb.sql(
            f"""
            WITH diffs AS (
                SELECT Date - LAG(Date) OVER (ORDER BY Date) AS delta FROM {scan}
            ),
            stats AS (SELECT median(delta) AS med FROM diffs WHERE delta IS NOT NULL)
            SELECT COALESCE(
                (SELECT COUNT(*) FROM diffs, stats WHERE delta > med * 3) * 1.0 /
                NULLIF((SELECT COUNT(*) FROM diffs WHERE delta IS NOT NULL), 0),
                0.0
            )
            """
        ).fetchone()
        if gap_ratio and gap_ratio > 0.10:
            warnings_.append(f"intraday gap ratio is high ({gap_ratio:.1%})")

    result["issues"] = issues
    result["warnings"] = warnings_
    if issues:
        result["status"] = "FAIL"
    elif warnings_:
        result["status"] = "WARN"
    return result


def check_all(data_dir: Path, pattern: str = "tech_training_data*.parquet") -> list[dict]:
    return [check_parquet_file(path) for path in discover_parquet_files(data_dir, pattern)]


def check_cross_file_consistency(data_dir: Path, pattern: str = "tech_training_data*.parquet") -> list[dict]:
    """Pair each ticker/interval's raw and stationary cache files and verify RawClose agrees
    on every overlapping Date. The two files are refreshed independently by market_data.py, so
    differing date coverage is expected (WARN); a RawClose mismatch on a shared date is not
    (FAIL) -- it means the two caches disagree about the same historical price.
    """
    files = discover_parquet_files(data_dir, pattern)
    groups: dict[tuple[str | None, str | None], dict[str, Path]] = {}
    for path in files:
        parsed = parse_cache_filename(path.name)
        if parsed is None:
            continue
        key = (parsed["ticker"], parsed["interval"])
        side = "stationary" if parsed["stationary"] else "raw"
        groups.setdefault(key, {})[side] = path

    results = []
    for (ticker, interval), sides in sorted(groups.items(), key=lambda kv: (kv[0][0] or "", kv[0][1] or "")):
        raw_path, stationary_path = sides.get("raw"), sides.get("stationary")
        label = ticker or "default"
        if interval:
            label = f"{label}_{interval}"

        result = {
            "ticker": label,
            "raw_file": raw_path.name if raw_path else None,
            "stationary_file": stationary_path.name if stationary_path else None,
            "status": "PASS",
            "overlap_rows": 0,
            "rawclose_mismatches": 0,
            "raw_only_dates": 0,
            "stationary_only_dates": 0,
            "issues": [],
            "warnings": [],
        }

        if not raw_path or not stationary_path:
            result["status"] = "SKIP"
            results.append(result)
            continue

        raw_ref = str(raw_path).replace("'", "''")
        stat_ref = str(stationary_path).replace("'", "''")
        overlap, raw_only, stationary_only, mismatches = duckdb.sql(
            f"""
            WITH r AS (SELECT Date, RawClose FROM read_parquet('{raw_ref}')),
                 s AS (SELECT Date, RawClose AS RawClose_s FROM read_parquet('{stat_ref}'))
            SELECT
                COUNT(*) FILTER (WHERE r.Date IS NOT NULL AND s.Date IS NOT NULL),
                COUNT(*) FILTER (WHERE r.Date IS NOT NULL AND s.Date IS NULL),
                COUNT(*) FILTER (WHERE r.Date IS NULL AND s.Date IS NOT NULL),
                COUNT(*) FILTER (
                    WHERE r.Date IS NOT NULL AND s.Date IS NOT NULL
                    AND ABS(r.RawClose - s.RawClose_s) > {RAWCLOSE_TOLERANCE}
                )
            FROM r FULL OUTER JOIN s USING (Date)
            """
        ).fetchone()

        result["overlap_rows"] = int(overlap)
        result["rawclose_mismatches"] = int(mismatches)
        result["raw_only_dates"] = int(raw_only)
        result["stationary_only_dates"] = int(stationary_only)

        if mismatches:
            result["issues"].append(f"RawClose disagrees on {mismatches} of {overlap} overlapping date(s)")
        if raw_only or stationary_only:
            result["warnings"].append(
                f"date coverage differs: {raw_only} date(s) only in raw, {stationary_only} only in stationary"
            )

        if result["issues"]:
            result["status"] = "FAIL"
        elif result["warnings"]:
            result["status"] = "WARN"
        results.append(result)

    return results
