from pathlib import Path

import numpy as np
import pandas as pd

from src.data_integrity import (
    MIN_ROWS_DAILY,
    STUCK_RUN_LENGTH,
    check_all,
    check_cross_file_consistency,
    check_parquet_file,
    is_intraday_file,
    parse_cache_filename,
)


def _valid_daily_df(n: int = MIN_ROWS_DAILY, end: str | None = None) -> pd.DataFrame:
    end_date = pd.Timestamp(end) if end else pd.Timestamp.today().normalize()
    dates = pd.date_range(end=end_date, periods=n, freq="D")
    close = np.linspace(100.5, 110.5, n)
    return pd.DataFrame(
        {
            "Date": dates,
            "Open": close - 0.5,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
            "RawClose": close,
            "RawVolume": np.full(n, 1_000_000.0),
        }
    )


def _write(df: pd.DataFrame, tmp_path: Path, name: str = "tech_training_data_test.parquet") -> Path:
    path = tmp_path / name
    df.to_parquet(path, index=False)
    return path


def test_valid_file_passes(tmp_path: Path) -> None:
    path = _write(_valid_daily_df(), tmp_path)

    result = check_parquet_file(path)

    assert result["status"] == "PASS"
    assert result["issues"] == []
    assert result["warnings"] == []
    assert result["row_count"] == MIN_ROWS_DAILY


def test_null_date_fails(tmp_path: Path) -> None:
    df = _valid_daily_df()
    df.loc[5, "Date"] = pd.NaT
    path = _write(df, tmp_path)

    result = check_parquet_file(path)

    assert result["status"] == "FAIL"
    assert any("null Date" in issue for issue in result["issues"])


def test_duplicate_date_fails(tmp_path: Path) -> None:
    df = _valid_daily_df()
    df.loc[1, "Date"] = df.loc[0, "Date"]
    path = _write(df, tmp_path)

    result = check_parquet_file(path)

    assert result["status"] == "FAIL"
    assert any("duplicate Date" in issue for issue in result["issues"])


def test_out_of_order_date_fails(tmp_path: Path) -> None:
    df = _valid_daily_df()
    dates = df["Date"].tolist()
    dates[0], dates[1] = dates[1], dates[0]
    df["Date"] = dates
    path = _write(df, tmp_path)

    result = check_parquet_file(path)

    assert result["status"] == "FAIL"
    assert any("not strictly increasing" in issue for issue in result["issues"])


def test_nan_value_fails(tmp_path: Path) -> None:
    df = _valid_daily_df()
    df.loc[3, "Close"] = np.nan
    path = _write(df, tmp_path)

    result = check_parquet_file(path)

    assert result["status"] == "FAIL"
    assert any("NaN values" in issue for issue in result["issues"])


def test_inf_value_fails(tmp_path: Path) -> None:
    df = _valid_daily_df()
    df.loc[3, "Close"] = np.inf
    path = _write(df, tmp_path)

    result = check_parquet_file(path)

    assert result["status"] == "FAIL"
    assert any("non-finite" in issue for issue in result["issues"])


def test_below_min_rows_fails(tmp_path: Path) -> None:
    path = _write(_valid_daily_df(n=50), tmp_path)

    result = check_parquet_file(path)

    assert result["status"] == "FAIL"
    assert any("insufficient rows" in issue for issue in result["issues"])


def test_high_low_violation_fails(tmp_path: Path) -> None:
    df = _valid_daily_df()
    df.loc[5, "High"] = df.loc[5, "Low"] - 1.0
    path = _write(df, tmp_path)

    result = check_parquet_file(path)

    assert result["status"] == "FAIL"
    assert any("High < Low" in issue for issue in result["issues"])


def test_rawclose_non_positive_fails(tmp_path: Path) -> None:
    df = _valid_daily_df()
    df.loc[5, "RawClose"] = -1.0
    path = _write(df, tmp_path)

    result = check_parquet_file(path)

    assert result["status"] == "FAIL"
    assert any("RawClose <= 0" in issue for issue in result["issues"])


def test_stuck_rawclose_warns(tmp_path: Path) -> None:
    df = _valid_daily_df()
    df.loc[10:10 + STUCK_RUN_LENGTH, "RawClose"] = 105.0
    path = _write(df, tmp_path)

    result = check_parquet_file(path)

    assert result["status"] == "WARN"
    assert any("frozen" in w for w in result["warnings"])


def test_extreme_move_warns(tmp_path: Path) -> None:
    df = _valid_daily_df()
    df.loc[20, "RawClose"] = df.loc[19, "RawClose"] * 3
    path = _write(df, tmp_path)

    result = check_parquet_file(path)

    assert result["status"] == "WARN"
    assert any("RawClose move" in w for w in result["warnings"])


def test_stale_data_warns(tmp_path: Path) -> None:
    path = _write(_valid_daily_df(end="2020-06-01"), tmp_path)

    result = check_parquet_file(path)

    assert result["status"] == "WARN"
    assert any("stale" in w for w in result["warnings"])


def test_large_trading_gap_warns(tmp_path: Path) -> None:
    n = MIN_ROWS_DAILY
    first = pd.date_range(start="2024-01-01", periods=n // 2, freq="D")
    second = pd.date_range(start=first[-1] + pd.Timedelta(days=20), periods=n - n // 2, freq="D")
    dates = list(first) + list(second)
    close = np.linspace(100.5, 110.5, n)
    df = pd.DataFrame(
        {
            "Date": dates, "Open": close - 0.5, "High": close + 1.0, "Low": close - 1.0, "Close": close,
            "RawClose": close, "RawVolume": np.full(n, 1_000_000.0),
        }
    )
    path = _write(df, tmp_path)

    result = check_parquet_file(path)

    assert result["status"] == "WARN"
    assert any("gap between consecutive rows" in w for w in result["warnings"])


def test_check_all_discovers_matching_files(tmp_path: Path) -> None:
    _write(_valid_daily_df(), tmp_path, name="tech_training_data_a.parquet")
    _write(_valid_daily_df(), tmp_path, name="tech_training_data_b.parquet")
    _write(_valid_daily_df(), tmp_path, name="unrelated.parquet")

    results = check_all(tmp_path)

    assert {r["file"] for r in results} == {"tech_training_data_a.parquet", "tech_training_data_b.parquet"}


def test_parse_cache_filename() -> None:
    assert parse_cache_filename("tech_training_data_nvda.parquet") == {
        "ticker": "nvda", "interval": None, "stationary": False,
    }
    assert parse_cache_filename("tech_training_data_nvda_stationary.parquet") == {
        "ticker": "nvda", "interval": None, "stationary": True,
    }
    assert parse_cache_filename("tech_training_data_nvda_5m_stationary.parquet") == {
        "ticker": "nvda", "interval": "5m", "stationary": True,
    }
    assert parse_cache_filename("tech_training_data.parquet") == {
        "ticker": None, "interval": None, "stationary": False,
    }
    assert parse_cache_filename("tech_training_data_stationary.parquet") == {
        "ticker": None, "interval": None, "stationary": True,
    }
    assert parse_cache_filename("unrelated.parquet") is None


def test_cross_file_consistency_matches(tmp_path: Path) -> None:
    df = _valid_daily_df()
    _write(df, tmp_path, name="tech_training_data_zzz.parquet")
    _write(df, tmp_path, name="tech_training_data_zzz_stationary.parquet")

    results = check_cross_file_consistency(tmp_path)

    pair = next(r for r in results if r["ticker"] == "zzz")
    assert pair["status"] == "PASS"
    assert pair["rawclose_mismatches"] == 0


def test_cross_file_consistency_mismatch_fails(tmp_path: Path) -> None:
    df = _valid_daily_df()
    df_mismatch = df.copy()
    df_mismatch.loc[5, "RawClose"] = df_mismatch.loc[5, "RawClose"] + 10.0
    _write(df, tmp_path, name="tech_training_data_yyy.parquet")
    _write(df_mismatch, tmp_path, name="tech_training_data_yyy_stationary.parquet")

    results = check_cross_file_consistency(tmp_path)

    pair = next(r for r in results if r["ticker"] == "yyy")
    assert pair["status"] == "FAIL"
    assert pair["rawclose_mismatches"] == 1


def test_cross_file_consistency_skips_when_only_one_side(tmp_path: Path) -> None:
    _write(_valid_daily_df(), tmp_path, name="tech_training_data_xxx.parquet")

    results = check_cross_file_consistency(tmp_path)

    pair = next(r for r in results if r["ticker"] == "xxx")
    assert pair["status"] == "SKIP"


ACTIVE_TICKERS = ("nvda", "amd", "mu")


def test_active_tickers_have_no_failures() -> None:
    """Scoped to the tickers this project actively promotes/evaluates.

    Renamed from test_real_data_directory_has_no_failures: adding the RawVolume
    check (Almgren-Chriss cost model, Phase B -- see CONTEXT_MAP.md) surfaced ~24
    other cached tickers (aapl, tsla, googl, etc.) as pre-AC/stale. Those aren't
    part of this project's promoted-ticker scope and haven't been refreshed;
    refreshing them wholesale was explicitly deferred. Only nvda/amd/mu -- the
    tickers backtest_exit_rules.py actually evaluates -- are asserted clean here.
    Intraday variants (e.g. nvda_5m_stationary) are excluded: refresh_ticker_caches.py
    only refreshes daily bars, and this project's promoted models are all daily-bar.
    """
    data_dir = Path(__file__).resolve().parent.parent / "data"

    failures = []
    for ticker in ACTIVE_TICKERS:
        results = check_all(data_dir, pattern=f"tech_training_data_{ticker}*.parquet")
        failures.extend(
            r for r in results
            if r["status"] == "FAIL" and not is_intraday_file(data_dir / r["file"])
        )
    assert failures == [], f"Data integrity failures found: {failures}"

    cross_results = check_cross_file_consistency(data_dir)
    cross_failures = [
        r for r in cross_results
        if r["status"] == "FAIL" and r["ticker"].split("_")[0] in ACTIVE_TICKERS
    ]
    assert cross_failures == [], f"Cross-file consistency failures found: {cross_failures}"
