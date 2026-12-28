"""Tests for scripts/score_paper_log.py. Expected numbers are hand-calculated literals."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

from experiments.crypto_carry_v1.spec import compute_forward_total_return
from experiments.hyperliquid_carry_v1.fetch_data import aggregate_hl_funding
from scripts.live_carry_snapshot import PAPER_RULE_VERSION
from scripts.score_paper_log import (
    _live_funding_fetcher,
    annualised_sharpe,
    executable_period,
    hour_stamps,
    max_drawdown,
    missed_days,
    model_period,
    needed_funding_hours,
    run,
    score_books,
    select_usable_books,
    update_funding_cache,
)

TRIAL = "b30_hedged_t3_vt15"
LATER = pd.Timestamp("2026-02-01T00:00:00Z")


def _ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def _entry(
    as_of: str,
    prices_at: str | None,
    weights: dict[str, float],
    marks: dict[str, float],
    **overrides: Any,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "as_of_utc": f"{as_of}T00:00:00Z",
        "trial_name": TRIAL,
        "rule_version": PAPER_RULE_VERSION,
        "eligibility_verified": True,
        "prices_at_utc": prices_at,
        "positions": [{"symbol": f"{s}-USD", "target_weight": w} for s, w in weights.items()],
        "hl_marks": {
            f"{s}-USD": {"hl_coin": "kPEPE" if s == "KPEPE" else s, "mark_px": px} for s, px in marks.items()
        },
    }
    entry.update(overrides)
    return entry


def _three_entries() -> list[dict[str, Any]]:
    """Book 1: long AAA, short kPEPE. Book 2: kPEPE exited, CCC short added. Book 3 stays open."""
    return [
        _entry("2026-01-01", "2026-01-02T12:00:00Z", {"AAA": 0.5, "KPEPE": -0.25}, {"AAA": 100.0, "KPEPE": 0.02}),
        _entry("2026-01-02", "2026-01-03T12:00:00Z", {"AAA": 0.2, "CCC": -0.3},
               {"AAA": 110.0, "KPEPE": 0.018, "CCC": 50.0}),
        _entry("2026-01-03", "2026-01-04T12:00:00Z", {"AAA": 0.1}, {"AAA": 99.0, "CCC": 55.0}),
    ]


_RATES = {"AAA": 0.0001, "kPEPE": 0.0001, "CCC": -0.0001}


def _funding(rates: dict[str, float] = _RATES) -> dict[str, pd.Series]:
    hours = pd.date_range("2026-01-02T00:00", "2026-01-05T00:00", freq="h", tz="UTC")
    return {coin: pd.Series(rate, index=hours) for coin, rate in rates.items()}


def _candles() -> pd.DataFrame:
    closes = {
        "AAA-USD": {"2026-01-01": 200.0, "2026-01-02": 210.0, "2026-01-03": 189.0},
        "KPEPE-USD": {"2026-01-01": 1.0, "2026-01-02": 0.96},
        "CCC-USD": {"2026-01-02": 20.0, "2026-01-03": 19.0},
    }
    rows = [
        {"timestamp": _ts(day), "symbol": sym, "raw_symbol": sym[:-4], "close": px,
         "volume": 1.0, "quote_volume": px}
        for sym, days in closes.items()
        for day, px in days.items()
    ]
    return pd.DataFrame(rows)


def test_two_period_pnl_long_short_exit_funding_and_costs() -> None:
    books, excluded = select_usable_books(_three_entries())
    assert not excluded
    scores = score_books(books, _candles(), _funding(), LATER)
    assert len(scores) == 2  # the third book is open
    first, second = scores.iloc[0], scores.iloc[1]

    # Period 1: +0.5 * 10% and -0.25 * -10%; long pays 0.0012, short receives 0.0006.
    assert first["price_ret"] == pytest.approx(0.075)
    assert first["funding_paid"] == pytest.approx(0.0006)
    assert first["turnover"] == pytest.approx(0.75)
    assert first["net_10bp"] == pytest.approx(0.074025)
    assert first["net_19bp"] == pytest.approx(0.0736875)

    # Period 2: both legs lose; a short under negative funding pays. kPEPE exit counts in turnover.
    assert second["price_ret"] == pytest.approx(-0.05)
    assert second["funding_paid"] == pytest.approx(0.0012)
    assert second["turnover"] == pytest.approx(0.85)
    assert second["net_10bp"] == pytest.approx(-0.051625)
    assert second["net_19bp"] == pytest.approx(-0.0520075)

    assert second["equity_10bp"] - 1.0 == pytest.approx(0.018578459375)
    assert max_drawdown(scores["net_10bp"].to_numpy()) == pytest.approx(-0.051625)

    assert first["model_net_10bp"] == pytest.approx(0.034025)
    assert second["model_net_10bp"] == pytest.approx(-0.006625)
    assert first["delay_cost"] == pytest.approx(0.04)
    assert second["delay_cost"] == pytest.approx(-0.045)


def test_funding_window_excludes_start_stamp_and_includes_end_stamp() -> None:
    books, _ = select_usable_books(
        [
            _entry("2026-01-01", "2026-01-02T12:00:00Z", {"AAA": 1.0}, {"AAA": 1.0}),
            _entry("2026-01-02", "2026-01-03T12:00:00Z", {"AAA": 1.0}, {"AAA": 1.0}),
        ]
    )
    series = pd.Series(0.0, index=pd.date_range("2026-01-02T12:00", "2026-01-03T12:00", freq="h", tz="UTC"))
    series.iloc[0] = 5.0  # stamp exactly at t_i: belongs to the previous period
    series.iloc[-1] = 0.01  # stamp exactly at t_{i+1}: belongs to this one
    price, paid = executable_period(books[0], books[1], {"AAA": series})
    assert (price, paid) == (0.0, pytest.approx(0.01))
    stamps = hour_stamps(_ts("2026-01-02T12:00:30"), _ts("2026-01-02T14:59:59"))
    assert list(stamps) == [_ts("2026-01-02T13:00"), _ts("2026-01-02T14:00")]


def test_model_pnl_matches_backtest_return_definition() -> None:
    """Cross-check against compute_forward_total_return fed by aggregate_hl_funding."""
    raw = [
        {"coin": "AAA", "time": int(h.timestamp() * 1000) + 7, "fundingRate": str(0.00001 * i), "premium": "0"}
        for i, h in enumerate(pd.date_range("2026-01-01T00:00", "2026-01-04T00:00", freq="h", tz="UTC"))
    ]
    daily = aggregate_hl_funding(raw)
    panel = pd.DataFrame(
        {
            "symbol": "AAA-USD",
            "timestamp": pd.date_range("2026-01-01", periods=3, freq="D", tz="UTC"),
            "close": [100.0, 103.0, 101.0],
        }
    ).merge(daily[["timestamp", "fwd_funding_1d"]], on="timestamp")
    expected = float(compute_forward_total_return(panel, horizon_days=1).iloc[0])

    books, _ = select_usable_books([_entry("2026-01-01", "2026-01-02T12:00:00Z", {"AAA": 1.0}, {"AAA": 1.0})])
    series = pd.Series(
        {pd.Timestamp(r["time"], unit="ms", tz="UTC").round("h"): float(r["fundingRate"]) for r in raw}
    )
    closes = {("AAA-USD", t): c for t, c in zip(panel["timestamp"], panel["close"])}
    price, paid = model_period(books[0], closes, {"AAA": series}, LATER)
    assert price - paid == pytest.approx(expected, abs=1e-15)
    # Hours 25..48 after 01-01 00:00 at 0.00001 * i: sum(25..48) = 876.
    assert paid == pytest.approx(0.00876)


def test_model_waits_for_bar_d_plus_1_to_close() -> None:
    books, _ = select_usable_books(_three_entries())
    assert model_period(books[0], {}, _funding(), _ts("2026-01-02T23:59")) is None
    with pytest.raises(ValueError, match="daily close for AAA-USD, KPEPE-USD"):
        model_period(books[0], {}, _funding(), _ts("2026-01-03T00:00"))


def test_missed_day_holds_book_longer_and_has_no_delay_cost() -> None:
    entries = _three_entries()
    books, _ = select_usable_books([entries[0], entries[2]])
    assert missed_days(books) == [_ts("2026-01-02")]
    books[1].marks["KPEPE-USD"] = 0.02
    scores = score_books(books, _candles(), _funding(), LATER)
    row = scores.iloc[0]
    assert row["holding_hours"] == 48.0
    assert row["missed_days"] == 1
    # 48 hourly stamps: 0.5 * 0.0048 - 0.25 * 0.0048.
    assert row["funding_paid"] == pytest.approx(0.0012)
    assert pd.isna(row["delay_cost"])


def test_missing_mark_raises_and_names_the_coin() -> None:
    entries = _three_entries()
    del entries[1]["hl_marks"]["KPEPE-USD"]
    books, _ = select_usable_books(entries)
    with pytest.raises(ValueError, match="Missing Hyperliquid mark for KPEPE-USD"):
        score_books(books, _candles(), _funding(), LATER)


def test_missing_funding_hour_raises_and_names_coin_and_hour() -> None:
    books, _ = select_usable_books(_three_entries())
    funding = _funding()
    funding["kPEPE"] = funding["kPEPE"].drop(_ts("2026-01-03T05:00"))
    with pytest.raises(ValueError, match=r"kPEPE: 1 hour\(s\) \[2026-01-03T05\]"):
        score_books(books, _candles(), funding, LATER)
    with pytest.raises(ValueError, match="kPEPE: 24 hour"):
        score_books(books, _candles(), {"AAA": _funding()["AAA"]}, LATER)


def test_book_selection_exclusions_late_flag_and_backfill() -> None:
    w, m = {"AAA": 1.0}, {"AAA": 1.0}
    legacy = {"as_of_utc": "2025-12-31T00:00:00Z", "trial_name": TRIAL, "positions": []}
    entries = [
        legacy,
        _entry("2026-01-01", "2026-01-02T12:00:00Z", w, m, trial_name="other"),
        _entry("2026-01-01", "2026-01-02T12:00:00Z", w, m, eligibility_verified=False),
        _entry("2026-01-01", None, w, m),
        _entry("2026-01-01", "2026-01-02T12:00:00Z", w, m, hl_marks={}),
        _entry("2026-01-01", "2026-01-01T23:00:00Z", w, m),
        _entry("2026-01-01", "2026-01-04T01:00:00Z", w, m),  # 49h
        _entry("2026-01-10", "2026-01-13T00:00:00Z", w, m),  # exactly 48h: late but used
        _entry("2026-01-11", "2026-01-13T12:00:00Z", w, m),
        _entry("2026-01-12", "2026-01-14T00:00:00Z", w, m),  # exactly 24h: not late
        _entry("2026-01-14", "2026-01-15T10:00:00Z", w, m),
        _entry("2026-01-13", "2026-01-15T11:00:00Z", w, m),  # backfilled after the 01-14 book
    ]
    books, excluded = select_usable_books(entries)
    assert [b.as_of.day for b in books] == [10, 11, 12, 14]
    assert [b.late for b in books] == [True, True, False, False]
    assert [reason for _, reason in excluded] == [
        f"rule_version is not {PAPER_RULE_VERSION}",
        "different trial",
        "eligibility not verified",
        "no prices_at_utc",
        "no hl_marks",
        "priced before the bar closed (-1.0h)",
        "priced 49.0h after the close (limit 48h)",
        "out of order: priced at or after a later book",
    ]
    assert excluded[-1][0].startswith("2026-01-13")


def test_sharpe_is_time_weighted_and_drawdown_counts_the_start() -> None:
    assert annualised_sharpe(np.array([0.01, 0.03]), np.array([1.0, 1.0])) == pytest.approx(27.01851, rel=1e-6)
    assert annualised_sharpe(np.array([0.01, 0.06]), np.array([1.0, 2.0])) == pytest.approx(27.29852, rel=1e-6)
    assert max_drawdown(np.array([-0.1, 0.05])) == pytest.approx(-0.1)


def test_funding_cache_fetches_only_missing_hours_with_exact_coin_names(tmp_path: Path) -> None:
    books, _ = select_usable_books(_three_entries())
    needed = needed_funding_hours(books[:2], LATER)
    assert set(needed) == {"AAA", "kPEPE"}  # case preserved
    calls: list[tuple[str, int, int]] = []

    def fetch(coin: str, start_ms: int, end_ms: int) -> list[dict[str, Any]]:
        calls.append((coin, start_ms, end_ms))
        hours = pd.date_range(
            pd.Timestamp(start_ms, unit="ms", tz="UTC").ceil("h"),
            pd.Timestamp(end_ms, unit="ms", tz="UTC"),
            freq="h",
        )
        # A few ms past the hour, as the API does.
        return [{"time": int(h.timestamp() * 1000) + 42, "fundingRate": "0.0001"} for h in hours]

    cache = tmp_path / "funding.parquet"
    funding = update_funding_cache(needed, cache, fetch)
    assert [c[0] for c in calls] == ["AAA", "kPEPE"]
    assert executable_period(books[0], books[1], funding)[1] == pytest.approx(0.0006)
    assert not list(tmp_path.glob("*.tmp"))

    calls.clear()
    update_funding_cache(needed, cache, fetch)
    assert calls == []

    update_funding_cache(needed_funding_hours(books, LATER), cache, fetch)
    aaa = [c for c in calls if c[0] == "AAA"]
    assert len(aaa) == 1
    # Cached through 01-03 12:00, so the request starts just before 01-03 13:00.
    assert aaa[0][1] == int(_ts("2026-01-03T12:59").timestamp() * 1000)


def test_empty_funding_response_is_not_cached_and_fails_scoring(tmp_path: Path) -> None:
    books, _ = select_usable_books(_three_entries())
    cache = tmp_path / "funding.parquet"
    funding = update_funding_cache(needed_funding_hours(books, LATER), cache, lambda *a: [])
    assert not cache.exists()
    with pytest.raises(ValueError, match="Missing Hyperliquid funding"):
        score_books(books, _candles(), funding, LATER)


def test_live_fetcher_sends_k_prefixed_coin_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def fake_post(self: httpx.Client, url: str, json: dict[str, Any], **kwargs: Any) -> httpx.Response:
        seen.append(json["coin"])
        return httpx.Response(200, request=httpx.Request("POST", url), json=[])

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    with httpx.Client() as client:
        assert _live_funding_fetcher(client)("kPEPE", 0, 1000) == []
    assert seen == ["kPEPE"]


def _run(tmp_path: Path, entries: list[dict[str, Any]]) -> pd.DataFrame | None:
    log = tmp_path / "paper.jsonl"
    log.write_bytes("".join(json.dumps(e) + "\r\n" for e in entries).encode("utf-8"))
    _candles().to_parquet(tmp_path / "candles.parquet", index=False)
    funding = _funding()

    def fetch(coin: str, start_ms: int, end_ms: int) -> list[dict[str, Any]]:
        s = funding[coin]
        return [
            {"time": int(h.timestamp() * 1000), "fundingRate": str(v)}
            for h, v in s.items()
            if start_ms <= h.timestamp() * 1000 <= end_ms
        ]

    before = log.read_bytes()
    result = run(
        paper_log=log,
        candle_cache=tmp_path / "candles.parquet",
        seed_path=tmp_path / "no_seed.parquet",
        funding_cache=tmp_path / "funding.parquet",
        scores_csv=tmp_path / "paper_scores.csv",
        fetch=fetch,
        now_utc=LATER,
    )
    assert log.read_bytes() == before
    return result


def test_run_writes_csv_and_never_the_log(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    scores = _run(tmp_path, _three_entries())
    assert scores is not None
    csv = pd.read_csv(tmp_path / "paper_scores.csv")
    assert csv["net_10bp"].tolist() == pytest.approx([0.074025, -0.051625])
    out = capsys.readouterr().out
    assert "open: not scored" in out
    assert "annualised Sharpe" not in out
    assert "STOP" not in out


def test_run_with_one_usable_book_says_so(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(tmp_path, _three_entries()[:1]) is None
    assert "Fewer than two usable books" in capsys.readouterr().out
    assert not (tmp_path / "paper_scores.csv").exists()


def test_stop_line_at_25_percent_drawdown(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _run(
        tmp_path,
        [
            _entry("2026-01-01", "2026-01-02T12:00:00Z", {"AAA": 1.0}, {"AAA": 100.0}),
            _entry("2026-01-02", "2026-01-03T12:00:00Z", {"AAA": 1.0}, {"AAA": 74.0}),
        ],
    )
    assert "STOP: executable drawdown at 19bp" in capsys.readouterr().out
