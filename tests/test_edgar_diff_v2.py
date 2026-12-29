"""Tests for edgar_diff_v2 (offline: fake SEC transport, fake prices, no real universe)."""

from __future__ import annotations

import datetime
import json
import subprocess
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

from experiments.edgar_diff_v1.fetch_data import MAX_FULL_TEXT_CHARS, extract_same_form_diff
from experiments.edgar_diff_v1.scorers import score_lexical
from experiments.edgar_diff_v2 import fetch_data as fd
from experiments.edgar_diff_v2 import run_sweep, universe
from experiments.edgar_diff_v2.scorers import (
    build_scores,
    build_tasks,
    effective_date,
    match_year_ago,
    score_texts,
    trailing_percentile,
)
from experiments.edgar_diff_v2.spec import (
    ELIGIBLE_COL,
    EdgarDiffV2Spec,
    _build_synthetic_panel,
    assemble_panel,
    assert_committed,
    shift_one_session,
)
from src.research.runner import evaluate_config
from src.research.validation import deflated_sharpe_ratio

SESSIONS = pd.DatetimeIndex(pd.bdate_range("2019-01-02", "2025-10-31", tz="UTC"))


def _filing(
    acc: str, form: str, filed: str, report: str, *, symbol: str = "AAA", excluded: bool = False
) -> dict[str, Any]:
    return {
        "symbol": symbol,
        "sector": "Technology",
        "accession": acc,
        "form": form,
        "filing_date": filed,
        "report_date": report,
        "acceptance_dt": f"{filed}T21:00:00Z",
        "excluded": excluded,
        "text_path": "" if excluded else f"clean_text/{symbol}/{acc}.txt",
    }


# --- Year-ago matching ---------------------------------------------------------------------------


@pytest.mark.parametrize("prior_report", ["2022-10-01", "2022-09-24"])  # 52- and 53-week years
def test_year_ago_match_handles_52_and_53_week_years(prior_report: str) -> None:
    current = _filing("c", "10-Q", "2023-11-01", "2023-09-30")
    prior = _filing("p", "10-Q", "2022-11-01", prior_report)
    quarter = _filing("q", "10-Q", "2023-08-01", "2023-07-01")
    other_form = _filing("k", "10-K", "2022-11-02", "2022-09-30")
    assert match_year_ago(current, [prior, quarter, other_form, current])["accession"] == "p"


def test_year_ago_missing_year_and_late_filed_comparison_give_no_match() -> None:
    current = _filing("c", "10-K", "2023-02-01", "2022-12-31")
    two_years = _filing("p", "10-K", "2021-02-01", "2020-12-31")
    filed_later = _filing("l", "10-K", "2023-06-01", "2021-12-31")
    assert match_year_ago(current, [two_years, filed_later]) is None
    assert match_year_ago({**current, "report_date": ""}, [two_years]) is None


def test_excluded_comparison_filing_gives_no_score_and_is_never_bridged() -> None:
    filings = pd.DataFrame(
        [
            _filing("k0", "10-K", "2020-02-01", "2019-12-31"),
            _filing("k1", "10-K", "2021-02-01", "2020-12-31", excluded=True),
            _filing("k2", "10-K", "2022-02-01", "2021-12-31"),
        ]
    )
    tasks, stats = build_tasks(filings)
    assert tasks == []  # k2 must not be compared with k0.
    assert stats["excluded_filings"] == 1
    assert stats["v1_comparison_excluded"] == 1
    assert stats["yoy_comparison_excluded"] == 1
    scores = build_scores(filings, {}, SESSIONS, min_peers=1)
    assert scores[["breadth_tfidf", "yoy_tfidf"]].isna().all().all()


# --- Percentile ----------------------------------------------------------------------------------


def _percentile_inputs(n: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    rng = np.random.default_rng(3)
    dates = pd.Series(pd.date_range("2022-01-03", periods=n, freq="3D", tz="UTC"))
    return dates, pd.Series(["10-Q"] * n), pd.Series(rng.uniform(size=n))


def test_percentile_needs_30_strictly_earlier_peers() -> None:
    dates, forms, values = _percentile_inputs(40)
    out = trailing_percentile(dates, forms, values)
    assert out.iloc[:30].isna().all()
    assert out.iloc[30:].notna().all()
    expected = (values.iloc[:30] < values.iloc[30]).mean()
    assert out.iloc[30] == pytest.approx(expected)
    # Same-day filings are not peers of each other.
    same_day = pd.Series([dates.iloc[0]] * 40)
    assert trailing_percentile(same_day, forms, values, min_peers=1).isna().all()


def test_percentile_is_causal_and_form_specific() -> None:
    dates, forms, values = _percentile_inputs(60)
    base = trailing_percentile(dates, forms, values, min_peers=5)
    changed = values.copy()
    changed.iloc[40:] = 100.0
    later = pd.Series(pd.date_range("2023-01-01", periods=5, tz="UTC"))
    extended = trailing_percentile(
        pd.concat([dates, later], ignore_index=True),
        pd.concat([forms, pd.Series(["10-Q"] * 5)], ignore_index=True),
        pd.concat([changed, pd.Series([-1.0] * 5)], ignore_index=True),
        min_peers=5,
    )
    pd.testing.assert_series_equal(base.iloc[:40], extended.iloc[:40])
    mixed = forms.copy()
    mixed.iloc[-1] = "10-K"
    assert np.isnan(trailing_percentile(dates, mixed, values, min_peers=5).iloc[-1])


def test_percentile_window_is_365_days() -> None:
    dates = pd.Series(pd.to_datetime(["2022-01-03", "2022-01-04", "2023-01-04"], utc=True))
    out = trailing_percentile(dates, pd.Series(["10-K"] * 3), pd.Series([1.0, 2.0, 3.0]), min_peers=1)
    assert out.iloc[2] == pytest.approx(1.0)  # Only 2022-01-04 is inside [own - 365d, own).


# --- Timing --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "accepted,expected",
    [
        ("2025-07-07T19:30:00Z", "2025-07-08"),  # Monday 15:30 ET -> Tuesday
        ("2025-07-11T20:30:00Z", "2025-07-15"),  # Friday 16:30 ET -> Tuesday
    ],
)
def test_filing_first_affects_the_session_after_t_eff(accepted: str, expected: str) -> None:
    t_eff = effective_date(accepted, accepted[:10], SESSIONS)
    shifted = shift_one_session(pd.Series([t_eff]), SESSIONS)
    assert shifted.iloc[0] == pd.Timestamp(expected, tz="UTC")

    dates = SESSIONS[(SESSIONS >= "2025-05-01") & (SESSIONS <= "2025-08-01")]
    prices = pd.DataFrame({"timestamp": dates, "symbol": "AAA", "close": 10.0, "fwd_return": 0.0})
    scores = pd.DataFrame(
        [{"symbol": "AAA", "sector": "Technology", "t_eff": t_eff, "breadth_tfidf": 0.5,
          "breadth_risk": 0.1, "yoy_tfidf": 0.5, "yoy_risk": 0.5}]
    )
    panel = assemble_panel(prices, scores)
    first = panel.loc[panel["breadth_tfidf"].notna(), "timestamp"].min()
    assert first == pd.Timestamp(expected, tz="UTC")
    assert panel.loc[panel["yoy_tfidf"].notna(), "timestamp"].min() == first
    undelayed = assemble_panel(prices, scores, delay_sessions=False)
    assert undelayed.loc[undelayed["breadth_tfidf"].notna(), "timestamp"].min() == t_eff


def test_filings_before_the_price_calendar_are_not_moved_onto_day_one() -> None:
    assert effective_date("2018-02-01T21:00:00Z", "2018-02-01", SESSIONS) is None
    assert shift_one_session(pd.Series(pd.to_datetime([None, SESSIONS[-1]], utc=True)), SESSIONS).isna().all()


def test_newer_unscored_filing_replaces_the_old_signal_and_staleness_is_130_days() -> None:
    dates = SESSIONS[(SESSIONS >= "2024-01-02") & (SESSIONS <= "2025-10-31")]
    prices = pd.DataFrame({"timestamp": dates, "symbol": "AAA", "close": 10.0, "fwd_return": 0.0})
    row = {"symbol": "AAA", "sector": "Energy"}
    values = {"breadth_tfidf": 0.5, "breadth_risk": 0.1, "yoy_tfidf": 0.5, "yoy_risk": 0.5}
    blank = dict.fromkeys(values, np.nan)
    scores = pd.DataFrame(
        [
            {**row, "t_eff": pd.Timestamp("2024-02-01", tz="UTC"), **values},
            {**row, "t_eff": pd.Timestamp("2024-05-01", tz="UTC"), **blank},
            {**row, "t_eff": pd.Timestamp("2024-08-01", tz="UTC"), **values},
        ]
    )
    panel = assemble_panel(prices, scores).set_index("timestamp")["yoy_tfidf"]
    assert panel.loc["2024-05-01"] == 0.5
    assert np.isnan(panel.loc["2024-05-02"])
    last = pd.Timestamp("2024-08-02", tz="UTC") + pd.Timedelta(days=130)
    assert panel.loc[panel.index <= last].iloc[-1] == 0.5
    assert panel.loc[panel.index > last].isna().all()


def test_panel_rejects_rows_after_data_end() -> None:
    dates = pd.date_range("2025-10-30", "2025-11-03", tz="UTC")
    prices = pd.DataFrame({"timestamp": dates, "symbol": "AAA", "close": 1.0, "fwd_return": np.nan})
    scores = pd.DataFrame(
        [{"symbol": "AAA", "sector": "Energy", "t_eff": dates[0], "breadth_tfidf": 1.0,
          "breadth_risk": 1.0, "yoy_tfidf": 1.0, "yoy_risk": 1.0}]
    )
    with pytest.raises(ValueError, match="after 2025-10-31"):
        assemble_panel(prices, scores)


# --- Scoring -------------------------------------------------------------------------------------


def _paragraphs(tag: str, n: int) -> list[str]:
    words = ["supply", "margin", "liquidity", "customers", "litigation", "growth", "operations"]
    return [f"Paragraph {tag} {i}: our {words[i % 7]} and {words[(i + 3) % 7]} outlook." for i in range(n)]


def test_v1_breadth_reproduces_v1_and_ignores_text_past_40000_chars() -> None:
    head = _paragraphs("shared", 800)
    prev = head + _paragraphs("tailold", 50)
    curr_a = head + _paragraphs("tailold", 50)
    curr_b = head + ["We face adverse litigation, losses, bankruptcy and ransomware risk."] * 200
    assert len("\n\n".join(head)) > MAX_FULL_TEXT_CHARS
    join = "\n\n".join

    v1_row = score_lexical(pd.DataFrame([extract_same_form_diff(prev, curr_b)])).iloc[0]
    ours = score_texts(join(prev), join(curr_b), MAX_FULL_TEXT_CHARS)
    assert ours["lex_tfidf_dist"] == v1_row["lex_tfidf_dist"]
    assert ours["lex_risk_word_delta"] == v1_row["lex_risk_word_delta"]

    assert score_texts(join(prev), join(curr_a), MAX_FULL_TEXT_CHARS) == ours
    full_a = score_texts(join(prev), join(curr_a), None)
    full_b = score_texts(join(prev), join(curr_b), None)
    assert full_b["lex_tfidf_dist"] > full_a["lex_tfidf_dist"]
    assert full_b["lex_risk_word_delta"] > full_a["lex_risk_word_delta"]


# --- Fetch: fail closed and date bounds ----------------------------------------------------------


def _body(seed: str) -> str:
    return "<html><body>" + "".join(f"<p>{p}</p>" for p in _paragraphs(seed, 120)) + "</body></html>"


class _FakeSEC:
    """Two companies, annual filings 2019-2023 plus one dated after the data end."""

    def __init__(self, bad: dict[str, str] | None = None) -> None:
        self.bad = bad or {}
        self.requests: list[str] = []
        self.ciks = {"AAPL": 1, "DGX": 2}

    def accession(self, cik: int, year: int) -> str:
        return f"000000000{cik}-{year % 100:02d}-000001"

    def handler(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.requests.append(url)
        if url.endswith("company_tickers.json"):
            return httpx.Response(
                200, json={str(i): {"ticker": t, "cik_str": c} for i, (t, c) in enumerate(self.ciks.items())}
            )
        if "/submissions/" in url:
            cik = int(url.rsplit("CIK", 1)[1].split(".")[0])
            years = [2019, 2020, 2021, 2022, 2023]
            filed = [f"{y}-02-15" for y in years] + ["2025-11-05"]
            accs = [self.accession(cik, y) for y in years] + [self.accession(cik, 2025)]
            recent = {
                "form": ["10-K"] * 6,
                "accessionNumber": accs,
                "filingDate": filed,
                "reportDate": [f"{y - 1}-12-31" for y in years] + ["2025-09-30"],
                "acceptanceDateTime": [f"{d}T21:00:00.000Z" for d in filed],
                "primaryDocument": [f"d{y}.htm" for y in years] + ["late.htm"],
            }
            return httpx.Response(200, json={"filings": {"recent": recent, "files": []}})
        name = url.rsplit("/", 1)[1]
        key = f"{url.split('/data/')[1].split('/')[0]}:{name}"
        if self.bad.get(key) == "http":
            return httpx.Response(404)
        if self.bad.get(key) == "empty":
            return httpx.Response(200, text="<html><body><p>Too short.</p></body></html>")
        return httpx.Response(200, text=_body(key))


def _install_fakes(monkeypatch: pytest.MonkeyPatch, sec: _FakeSEC) -> dict[str, Any]:
    captured: dict[str, Any] = {}
    monkeypatch.setattr(fd, "make_client", lambda: httpx.Client(transport=httpx.MockTransport(sec.handler)))

    def fake_prices(tickers: list[str], start: str, end: str, out_path: Path) -> pd.DataFrame:
        captured.update(start=start, end=end)
        dates = SESSIONS[(SESSIONS >= start) & (SESSIONS <= end)]
        rng = np.random.default_rng(5)
        frames = [
            pd.DataFrame(
                {
                    "timestamp": dates,
                    "symbol": t,
                    "close": 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates)))),
                    "fwd_return": rng.normal(0, 0.05, len(dates)),
                }
            )
            for t in tickers
        ]
        panel = pd.concat(frames, ignore_index=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        panel.to_parquet(out_path, index=False)
        return panel

    monkeypatch.setattr(fd, "fetch_prices", fake_prices)
    return captured


def _args(tmp_path: Path, stage: str) -> list[str]:
    return ["--stage", stage, "--tickers", "AAPL,DGX", "--artifacts-dir", str(tmp_path),
            "--min-peers", "1", "--workers", "2"]


@pytest.mark.parametrize("kind,stage_name", [("http", "download"), ("empty", "near_empty")])
def test_failed_or_near_empty_filing_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, stage_name: str
) -> None:
    sec = _FakeSEC(bad={"2:d2021.htm": kind})
    _install_fakes(monkeypatch, sec)
    (tmp_path / "filings.parquet").write_bytes(b"stale")
    (tmp_path / "panel_1d.parquet").write_bytes(b"stale")
    assert run_sweep.main(_args(tmp_path, "all")) == 1
    failures = json.loads((tmp_path / "failures.json").read_text(encoding="utf-8"))
    assert [(f["symbol"], f["stage"], f["accession"]) for f in failures] == [
        ("DGX", stage_name, sec.accession(2, 2021))
    ]
    assert not (tmp_path / "filings.parquet").exists()
    assert not (tmp_path / "scores.parquet").exists()
    assert not (tmp_path / "panel_1d.parquet").exists()
    assert run_sweep.main(_args(tmp_path, "score")) == 1


def test_exclusion_is_the_only_way_past_and_nothing_after_data_end_is_requested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sec = _FakeSEC(bad={"2:d2021.htm": "http"})
    captured = _install_fakes(monkeypatch, sec)
    pd.DataFrame([{"accession": sec.accession(2, 2021), "reason": "404 at SEC"}]).to_csv(
        tmp_path / "excluded_filings.csv", index=False
    )
    assert run_sweep.main(_args(tmp_path, "all")) == 0
    assert captured == {"start": "2019-01-02", "end": "2025-10-31"}
    assert not any("late.htm" in url or "d2021.htm" in url and "/data/2/" in url for url in sec.requests)

    stats = json.loads((tmp_path / "score_stats.json").read_text(encoding="utf-8"))
    assert stats["excluded_filings"] == 1
    assert stats["yoy_comparison_excluded"] == 1  # DGX 2022 must not fall back to 2020.
    scores = pd.read_parquet(tmp_path / "scores.parquet").set_index("accession")
    assert np.isnan(scores.loc[sec.accession(2, 2022), "yoy_raw_tfidf"])
    assert np.isfinite(scores.loc[sec.accession(2, 2023), "yoy_raw_tfidf"])
    panel = pd.read_parquet(tmp_path / "panel_1d.parquet")
    assert panel["timestamp"].max() <= pd.Timestamp("2025-10-31", tz="UTC")
    assert panel["timestamp"].min() >= pd.Timestamp("2019-07-01", tz="UTC")

    # Test runs never write a file called leaderboard.csv.
    assert (tmp_path / "test_leaderboard.csv").exists()
    assert not (tmp_path / "leaderboard.csv").exists()
    board = pd.read_csv(tmp_path / "test_leaderboard.csv")
    assert len(board) == 3 and (board["n_trials_merged"] == 9).all()
    for _, row in board.iterrows():
        expected = deflated_sharpe_ratio(
            row["net_sharpe"] / row["periods_per_year"] ** 0.5, int(row["n_periods"]), 9,
            row["skew"], row["kurtosis"],
        )
        assert row["dsr_9"] == pytest.approx(expected)
        assert row["dsr_multi_trial"] == pytest.approx(expected)
    robustness = pd.read_csv(tmp_path / "robustness.csv", dtype={"key": str})
    assert {"cost_7bp", "cost_22bp", "same_session", "ic_t_newey_west"} <= set(robustness["check"])
    assert (robustness["check"] == "phase_net_sharpe").sum() == 3 * 21

    # Phase 0 is the leaderboard number.
    phase0 = robustness.loc[(robustness["check"] == "phase_net_sharpe") & (robustness["key"] == "00")]
    by_trial = {json.loads(p)["name"]: s for p, s in zip(board["params_json"], board["net_sharpe"])}
    for trial, value in zip(phase0["trial"], phase0["value"]):
        assert value == pytest.approx(by_trial[trial])

    # A second run reuses the cache and requests no filing again.
    before = len([u for u in sec.requests if "/Archives/" in u])
    assert run_sweep.main(_args(tmp_path, "fetch")) == 0
    assert len([u for u in sec.requests if "/Archives/" in u]) == before


def test_download_refuses_a_filing_dated_after_data_end(tmp_path: Path) -> None:
    late = {**_filing("x", "10-Q", "2025-11-03", "2025-09-30"), "accession_nodash": "x",
            "primary_document": "x.htm"}
    with httpx.Client(transport=httpx.MockTransport(lambda r: pytest.fail("requested"))) as client:
        with pytest.raises(ValueError, match="outside the allowed window"):
            fd.download_filings(client, fd.RateLimiter(), [late], tmp_path)


def test_cli_guards(tmp_path: Path) -> None:
    for argv in (
        ["--stage", "sweep", "--min-peers", "3"],
        ["--stage", "fetch", "--tickers", "AAPL"],
        ["--stage", "fetch", "--tickers", "AAPL", "--artifacts-dir", str(fd.EXP_DIR / "artifacts")],
        ["--stage", "universe", "--tickers", "AAPL", "--artifacts-dir", str(tmp_path)],
        ["--stage", "score", "--workers", "7"],
    ):
        with pytest.raises(ValueError):
            run_sweep.make_context(run_sweep.build_parser().parse_args(argv))
    real = run_sweep.make_context(run_sweep.build_parser().parse_args(["--stage", "sweep"]))
    assert real.min_peers == 30 and real.out_dir == fd.EXP_DIR and not real.test_run


def test_preregistration_requires_committed_unmodified_files(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false",
             *args],
            cwd=tmp_path, check=True, capture_output=True,
        )

    git("init")
    target = tmp_path / "universe.csv"
    target.write_text("symbol\nA\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="committed"):
        assert_committed([target], tmp_path)
    git("add", "universe.csv")
    with pytest.raises(RuntimeError, match="committed"):
        assert_committed([target], tmp_path)
    git("commit", "-m", "x")
    assert_committed([target], tmp_path)
    target.write_text("symbol\nB\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="committed"):
        assert_committed([target], tmp_path)


# --- Universe ------------------------------------------------------------------------------------


def _pool(n: int) -> list[dict[str, Any]]:
    frame = {"data": [{"cik": i, "accn": f"acc-{i}", "entityName": f"Co {i}", "loc": "US-TX",
                       "val": 1_000_000_000} for i in range(1, n + 1)]}
    frame["data"] += [
        {"cik": 9001, "accn": "a", "entityName": "Foreign", "loc": "CA-ON", "val": 1_000_000_000},
        {"cik": 9002, "accn": "a", "entityName": "Big", "loc": "US-NY", "val": 20_000_000_000},
        {"cik": 9003, "accn": "a", "entityName": "Tiny", "loc": "US-NY", "val": 100_000_000},
    ]
    return universe.filter_float_pool(frame)


def _company(cik: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    # Two thirds software, the rest spread out; every 5th files its frames 10-K too late.
    sic = "7372" if cik % 3 else str(4900 + cik % 2)
    subs = {"sic": sic, "tickers": [f"T{cik}"], "exchanges": ["OTC" if cik % 11 == 0 else "Nasdaq"]}
    filed = "2019-07-15" if cik % 5 == 0 else "2019-02-20"
    return subs, [{"accession": f"acc-{cik}", "form": "10-K", "filing_date": filed}]


def test_universe_draw_is_deterministic_point_in_time_and_sector_capped() -> None:
    pool = _pool(200)
    assert len(pool) == 200
    symbols = {i: f"T{i}" for i in range(1, 201)}
    first = universe.shuffled_candidates(pool, symbols, excluded_ciks={1, 2})
    again = universe.shuffled_candidates(list(reversed(pool)), symbols, excluded_ciks={1, 2})
    assert first == again
    assert {1, 2}.isdisjoint(c["cik"] for c in first)
    assert [c["cik"] for c in first] != sorted(c["cik"] for c in first)

    def draw() -> tuple[pd.DataFrame, dict[str, int]]:
        return universe.draw_universe(
            first, _company, lambda s: (6e6, 120), target=40, max_per_sector=20
        )

    table, funnel = draw()
    pd.testing.assert_frame_equal(table, draw()[0])
    assert len(table) == 40 == funnel["sector_cap"]
    assert table["sector"].value_counts().max() <= 20
    assert not (table["cik"] % 5 == 0).any()  # Late 10-K is not point-in-time.
    assert not (table["cik"] % 11 == 0).any()  # OTC
    assert table["draw_order"].is_monotonic_increasing
    assert universe.MAX_PER_SECTOR / universe.TARGET_SIZE < 0.25
    with pytest.raises(RuntimeError, match="exhausted"):
        universe.draw_universe(first, _company, lambda s: (1e6, 120), target=40)


def test_universe_filters_use_nothing_after_june_2019(monkeypatch: pytest.MonkeyPatch) -> None:
    index = pd.DatetimeIndex(["2019-06-27", "2019-06-28", "2019-07-01"]).tz_localize("America/New_York")
    history = pd.DataFrame({"Close": [10.0, 20.0, 1e9], "Volume": [1.0, 1.0, 1e9]}, index=index)
    assert universe.median_dollar_volume(history) == (15.0, 2)

    seen: dict[str, Any] = {}

    class _Ticker:
        def __init__(self, symbol: str) -> None:
            pass

        def history(self, **kwargs: Any) -> pd.DataFrame:
            seen.update(kwargs)
            return history

    import yfinance as yf

    monkeypatch.setattr(yf, "Ticker", _Ticker)
    universe.fetch_history("T1")
    assert seen == {"start": "2019-01-02", "end": "2019-06-29", "auto_adjust": False}
    assert yf.config.debug.hide_exceptions is True

    filings = [{"accession": "a", "form": "10-K", "filing_date": "2019-07-01"},
               {"accession": "b", "form": "10-K/A", "filing_date": "2019-03-01"}]
    assert not universe.has_original_10k(filings, "a")
    assert not universe.has_original_10k(filings, "b")


def test_universe_download_failure_is_not_treated_as_no_data(monkeypatch: pytest.MonkeyPatch) -> None:
    import yfinance as yf

    class _Ticker:
        def __init__(self, symbol: str) -> None:
            pass

        def history(self, **kwargs: Any) -> pd.DataFrame:
            raise ConnectionError("offline")

    monkeypatch.setattr(yf, "Ticker", _Ticker)
    monkeypatch.setattr(universe.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="Price download failed"):
        universe.fetch_history("T1")


def test_run_universe_writes_once_with_funnel_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sics = ["7372", "2834", "6022", "4911", "1311", "3560"]
    n = 220
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        requested.append(url)
        if "frames" in url:
            data = [{"cik": i, "accn": f"acc-{i}", "entityName": f"Co {i}", "loc": "US-TX",
                     "val": 1_000_000_000} for i in range(1, n + 1)]
            return httpx.Response(200, json={"data": data})
        if url.endswith("company_tickers.json"):
            tickers = {str(i): {"ticker": f"T{i}", "cik_str": i} for i in range(1, n + 1)}
            return httpx.Response(200, json=tickers)
        cik = int(url.rsplit("CIK", 1)[1].split(".")[0])
        recent = {"form": ["10-K"], "accessionNumber": [f"acc-{cik}"], "filingDate": ["2019-02-20"],
                  "primaryDocument": ["a.htm"]}
        return httpx.Response(200, json={
            "sic": sics[cik % len(sics)], "tickers": [f"T{cik}"], "exchanges": ["NYSE"],
            "filings": {"recent": recent, "files": []},
        })

    class _NoWait:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def wait(self) -> None:
            pass

    priced: list[str] = []

    def history(symbol: str) -> pd.DataFrame:
        priced.append(symbol)
        index = pd.bdate_range("2019-01-02", "2019-06-28", tz="America/New_York")
        return pd.DataFrame({"Close": 50.0, "Volume": 200_000.0}, index=index)

    monkeypatch.setattr(universe, "make_client", lambda: httpx.Client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(universe, "RateLimiter", _NoWait)
    monkeypatch.setattr(universe, "fetch_history", history)
    artifacts, out = tmp_path / "artifacts", tmp_path / "out"
    out.mkdir()

    table = universe.run_universe(artifacts, out)
    saved = pd.read_csv(out / "universe.csv")
    assert list(saved.columns) == list(universe.UNIVERSE_COLUMNS)
    assert len(saved) == 150 and saved["sector"].value_counts().max() <= 37
    funnel = pd.read_csv(out / "universe_funnel.csv").set_index("stage")["count"]
    assert funnel["frames_records"] == n and funnel["sector_cap"] == 150
    with pytest.raises(FileExistsError):
        universe.run_universe(artifacts, out)

    # A redraw from the caches gives the same table without new requests.
    before = (len(requested), len(priced))
    (out / "universe.csv").unlink()
    pd.testing.assert_frame_equal(universe.run_universe(artifacts, out), table)
    assert (len(requested), len(priced)) == before


def test_real_panel_load_checks_preregistration(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def refuse() -> None:
        raise RuntimeError("not committed")

    monkeypatch.setattr("experiments.edgar_diff_v2.spec.assert_preregistered", refuse)
    spec = EdgarDiffV2Spec(tmp_path)
    with pytest.raises(RuntimeError, match="not committed"):
        spec.load_panel(spec.default_configs()[0])


def test_sector_mapping() -> None:
    assert universe.sector_from_sic("7372") == "Technology"
    assert universe.sector_from_sic("2834") == "Health Care"
    assert universe.sector_from_sic("6798") == "Real Estate"
    assert universe.sector_from_sic("6022") == "Financials"
    assert universe.sector_from_sic("") == "Other"


# --- Spec, DSR, decision rule --------------------------------------------------------------------


def test_sector_neutral_ranks_ignore_a_uniform_sector_shift() -> None:
    spec = EdgarDiffV2Spec(require_prereg=False)
    sector_cfg = spec.default_configs()[2]
    plain_cfg = spec.default_configs()[1]
    panel = _build_synthetic_panel(n_days=30)
    shifted = panel.copy()
    shifted.loc[shifted["sector"] == "Technology", ["yoy_tfidf", "yoy_risk"]] += 10.0

    pd.testing.assert_frame_equal(
        spec.compute_features(panel, sector_cfg), spec.compute_features(shifted, sector_cfg)
    )
    assert not spec.compute_features(panel, plain_cfg).equals(spec.compute_features(shifted, plain_cfg))


def test_small_sectors_are_pooled_and_eligibility_is_per_trial() -> None:
    spec = EdgarDiffV2Spec(require_prereg=False)
    panel = _build_synthetic_panel(n_days=2)
    panel.loc[panel["symbol"] >= "SYN09", "sector"] = "Energy"  # 3 names -> pooled.
    panel.loc[panel["symbol"] == "SYN00", ["yoy_tfidf", "yoy_risk"]] = np.nan
    breadth, yoy, sector = (spec.compute_features(panel, c) for c in spec.default_configs())
    rows = panel["symbol"] == "SYN00"
    assert (breadth.loc[rows, ELIGIBLE_COL] == 1.0).all()
    assert (yoy.loc[rows, ELIGIBLE_COL] == 0.0).all()
    assert sector.loc[panel["symbol"] >= "SYN09", "yoy_tfidf"].notna().all()
    score = spec.fit_predict(yoy, panel["fwd_return"], yoy, spec.default_configs()[1])
    assert score[rows].isna().all()


def test_configs_and_smoke() -> None:
    spec = EdgarDiffV2Spec(require_prereg=False)
    configs = spec.default_configs()
    assert [c.params["name"] for c in configs] == ["v1_breadth", "fulltext_yoy", "fulltext_yoy_sector"]
    for cfg in configs:
        assert (cfg.fee_bps, cfg.spread_bps, cfg.rebalance_step) == (2.0, 10.0, 21)
        assert (cfg.purge_bars, cfg.embargo_bars, cfg.n_splits, cfg.top_frac) == (22, 21, 5, 0.2)
        assert cfg.holdout_start == "2025-11-01" and cfg.resolved_label_horizon_bars == 21
    for cfg in spec.default_configs(smoke=True):
        row, scored = evaluate_config(spec, cfg, smoke=True)
        assert scored["score"].notna().any() and row["holdout_unlocked"] is False


def test_dsr_counts_nine_trials() -> None:
    row = pd.Series({"net_sharpe": 1.6, "periods_per_year": 12.0, "n_periods": 60, "skew": 0.1,
                     "kurtosis": 3.5})
    per_period = 1.6 / 12.0**0.5
    assert run_sweep.dsr_for_total_trials(row) == deflated_sharpe_ratio(per_period, 60, 9, 0.1, 3.5)
    assert run_sweep.dsr_for_total_trials(row) < deflated_sharpe_ratio(per_period, 60, 3, 0.1, 3.5)


@pytest.mark.parametrize(
    "sharpe,dd,dsr,ic,t,expected",
    [
        (1.51, -0.34, 0.951, 0.0, 0.0, "ASK_HOLDOUT"),
        (1.50, -0.34, 0.951, 0.02, 2.0, "PLAN_4C"),  # Sharpe must exceed 1.5.
        (1.51, -0.35, 0.951, 0.02, 2.0, "PLAN_4C"),  # DD must be better than -35%.
        (1.51, -0.34, 0.95, 0.02, 2.0, "PLAN_4C"),  # DSR must exceed 0.95.
        (0.50, -0.60, 0.10, 0.02, 2.0, "PLAN_4C"),
        (0.49, -0.10, 0.10, 0.02, 2.0, "CLOSE"),
        (0.50, -0.10, 0.10, 0.0199, 2.0, "CLOSE"),
        (0.50, -0.10, 0.10, 0.02, 1.99, "CLOSE"),
        (0.50, -0.10, 0.10, 0.02, float("nan"), "CLOSE"),
    ],
)
def test_decision_rule_boundaries(
    sharpe: float, dd: float, dsr: float, ic: float, t: float, expected: str
) -> None:
    assert run_sweep.decide(sharpe, dd, dsr, ic, t) == expected


def test_newey_west_t_penalizes_autocorrelation() -> None:
    rng = np.random.default_rng(1)
    noise = pd.Series(rng.normal(0.02, 0.1, 500))
    iid = run_sweep.newey_west_t(noise, lags=0)
    assert iid == pytest.approx(noise.mean() / (noise.std(ddof=0) / np.sqrt(500)))
    smooth = noise.rolling(21, min_periods=1).mean()
    assert abs(run_sweep.newey_west_t(smooth)) < abs(run_sweep.newey_west_t(smooth, lags=0))
    assert np.isnan(run_sweep.newey_west_t(run_sweep.daily_ic(pd.DataFrame(
        columns=["timestamp", "score", "fwd_return"]))))
    assert datetime.date.fromisoformat(fd.DATA_END) < datetime.date(2025, 11, 1)


def test_sector_ranks_have_zero_mean_for_every_group_size():
    from experiments.edgar_diff_v2.spec import centered_group_ranks

    sizes = {"a": 1, "b": 5, "c": 37}
    groups = pd.Series([g for g, n in sizes.items() for _ in range(n)])
    raw = pd.DataFrame({"x": np.random.default_rng(0).normal(size=len(groups))})
    eligible = pd.Series(True, index=raw.index)
    ranked = centered_group_ranks(raw, groups, eligible)["x"]
    by_group = ranked.groupby(groups)
    assert np.allclose(by_group.mean(), 0.0)
    assert np.allclose(by_group.max(), -by_group.min())  # No long/short tilt for small sectors.
    eligible.iloc[-1] = False
    assert np.isnan(centered_group_ranks(raw, groups, eligible)["x"].iloc[-1])


@pytest.mark.parametrize(("sic", "ok"), [("6221", False), ("6770", False), ("6211", True)])
def test_funds_and_shells_are_not_operating_companies(sic, ok):
    from experiments.edgar_diff_v2.universe import is_listed_operating_company

    company = {"sic": sic, "tickers": ["ABC"], "exchanges": ["NYSE"]}
    assert is_listed_operating_company(company, "ABC") is ok


def test_committed_exclusion_list_cannot_go_missing(tmp_path: Path) -> None:
    import subprocess

    from experiments.edgar_diff_v2.spec import assert_exclusions_committed

    def git(*args: str) -> None:
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", *identity, *args], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    git("commit", "--allow-empty", "-m", "start")
    assert_exclusions_committed(tmp_path, tmp_path)  # Never committed: optional.
    path = tmp_path / "excluded_filings.csv"
    path.write_text("accession,reason\na,b\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "exclude")
    assert_exclusions_committed(tmp_path, tmp_path)
    path.unlink()
    with pytest.raises(RuntimeError, match="does not exist"):
        assert_exclusions_committed(tmp_path, tmp_path)


def test_sweep_refuses_a_panel_built_with_other_exclusions(tmp_path: Path) -> None:
    from experiments.edgar_diff_v2 import run_sweep

    ctx = run_sweep.RunContext(tmp_path, tmp_path, ("AAA",), 3, 1)
    pd.DataFrame({"accession": ["x"], "excluded": [False]}).to_parquet(tmp_path / "filings.parquet")
    pd.DataFrame({"accession": ["x"], "reason": ["bad"]}).to_csv(ctx.excluded_path, index=False)
    with pytest.raises(run_sweep.fd.FetchError, match="changed since the fetch"):
        run_sweep.stage_sweep(ctx)


def test_near_empty_filing_leaves_the_cache(tmp_path: Path) -> None:
    import os

    from experiments.edgar_diff_v2 import fetch_data

    filing = {"symbol": "AAA", "accession": "a-1", "accession_nodash": "a1"}
    raw = fetch_data.raw_path(tmp_path, "AAA", "a1")
    clean = tmp_path / fetch_data.clean_relpath("AAA", "a1")
    for path in (raw, clean):
        path.parent.mkdir(parents=True)
        path.write_text("short page", encoding="utf-8")
    os.utime(clean, (raw.stat().st_mtime + 5, raw.stat().st_mtime + 5))
    timing, _ = fetch_data.clean_filings([filing], tmp_path)
    assert [f.stage for f in timing.failures] == ["near_empty"]
    assert not raw.exists() and not clean.exists()
    assert raw.with_suffix(".near_empty").exists()


def test_interrupted_download_cancels_the_queue(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import time

    from experiments.edgar_diff_v2 import fetch_data

    started: list[str] = []

    def slow(client, limiter, symbol, filing, artifacts_dir):
        started.append(filing["accession"])
        time.sleep(0.05)

    def interrupt(self, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(fetch_data, "fetch_raw_filing_html", slow)
    monkeypatch.setattr("src.research.progress.ProgressTracker.update", interrupt)
    filings = [
        {"symbol": "AAA", "accession": str(i), "accession_nodash": str(i),
         "filing_date": "2020-01-02", "primary_document": "d.htm"}
        for i in range(200)
    ]
    with pytest.raises(KeyboardInterrupt):
        fetch_data.download_filings(None, None, filings, tmp_path, workers=2)
    assert len(started) < 50


@pytest.mark.parametrize("extra", [[], ["--smoke"]])
def test_run_experiment_cannot_overwrite_the_v2_leaderboard(monkeypatch: pytest.MonkeyPatch, extra) -> None:
    from scripts import run_experiment

    monkeypatch.setattr("sys.argv", ["run_experiment.py", "--exp", "edgar_diff_v2", "--merge-shards", *extra])
    with pytest.raises(SystemExit) as stop:
        run_experiment.main()
    assert stop.value.code == 2
