"""Tests for the dev-only missing-forward-return check."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from experiments.crypto_carry_v1.spec import compute_forward_total_return
from scripts.check_missing_return_impact import build_cases, classify_missing, exclude_purged_missing


def _first_day(df: pd.DataFrame) -> pd.DataFrame:
    return df.loc[df["timestamp"] == pd.Timestamp("2022-01-01", tz="UTC")].set_index("symbol")


def _panel() -> pd.DataFrame:
    def rows(sym: str, days: list[str], closes: list[float], funding: list[float]) -> list[dict[str, object]]:
        return [
            {"timestamp": pd.Timestamp(d, tz="UTC"), "symbol": sym, "close": c, "fwd_funding_1d": f}
            for d, c, f in zip(days, closes, funding)
        ]

    panel = pd.DataFrame(
        rows("GAP", ["2022-01-01", "2022-01-04", "2022-01-05"], [100.0, 110.0, 110.0], [0.01, 0.0, 0.0])
        + rows("HALT", ["2022-01-01", "2022-04-20", "2022-04-21"], [100.0, 50.0, 50.0], [0.0, 0.0, 0.0])
        + rows("NOFUND", ["2022-01-01", "2022-01-02"], [100.0, 90.0], [np.nan, 0.0])
    )
    return panel.assign(fwd_return=compute_forward_total_return(panel, horizon_days=1))


def test_classify_missing_separates_causes_and_known_returns() -> None:
    first = _first_day(classify_missing(_panel()))
    assert first["cause"].to_dict() == {
        "GAP": "archive_gap", "HALT": "data_ends", "NOFUND": "funding_missing"
    }
    assert first.loc["GAP", "known_return"] == pytest.approx(0.09)  # +10% price, 1% funding paid
    assert first.loc["NOFUND", "known_return"] == pytest.approx(-0.10)
    assert np.isnan(first.loc["HALT", "known_return"])  # a 109-day move is not one day's return


def test_build_cases_only_stresses_rows_where_data_ends() -> None:
    panel = _panel().assign(score=1.0)
    cases = build_cases(panel, classify_missing(panel), ["symbol", "score", "fwd_return"])
    day1 = {name: _first_day(df)["fwd_return"] for name, df in cases.items()}
    assert day1["old"].empty and day1["flat"].isna().all()
    for name, move in (("best_known", 0.0), ("stress_down", -0.5), ("stress_up", 0.5)):
        assert day1[name]["HALT"] == move
        assert day1[name]["GAP"] == pytest.approx(0.09)
        assert day1[name]["NOFUND"] == pytest.approx(-0.10)


def test_exclude_purged_missing_keeps_boundary_rows_unfilled() -> None:
    # Add a trailing dev day whose forward return was nulled by the vault boundary purge.
    rows = [
        {"timestamp": pd.Timestamp("2022-01-01", tz="UTC"), "symbol": "A", "close": 100.0, "fwd_funding_1d": 0.0, "fwd_return": 0.02, "score": 1.0},
        {"timestamp": pd.Timestamp("2022-01-02", tz="UTC"), "symbol": "A", "close": 102.0, "fwd_funding_1d": 0.0, "fwd_return": 0.05, "score": 1.0},
    ]
    raw_dev = pd.DataFrame(rows)
    purged_dev = raw_dev.copy()
    purged_dev.loc[1, "fwd_return"] = np.nan

    # Simulate classify_missing having marked day 2 as data_ends on purged_dev.
    fake_missing = classify_missing(purged_dev)
    filtered = exclude_purged_missing(fake_missing, raw_dev, purged_dev)
    assert filtered.empty

    cases = build_cases(
        purged_dev,
        filtered,
        ["symbol", "score", "fwd_return"],
        unpurged_scored=raw_dev,
    )
    # "old" retains the unpurged label; every purged case leaves the boundary row NaN.
    assert cases["old"].loc[1, "fwd_return"] == pytest.approx(0.05)
    for name in ("flat", "best_known", "stress_down", "stress_up"):
        assert np.isnan(cases[name].loc[1, "fwd_return"])
