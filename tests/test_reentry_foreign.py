"""Foreign-market test of the `halfway` buy-back rule (scripts/reentry_foreign.py). Synthetic data only:
no network, nothing read from or written to data/."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "scripts"))

from src.fund_backtest import cagr, max_drawdown  # noqa: E402

import reentry_foreign as rf  # noqa: E402


def _ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s)


def _frame(dates, close) -> pd.DataFrame:
    return pd.DataFrame({"Date": pd.DatetimeIndex(dates), "Close": np.asarray(close, dtype=float)})


def _walk(seed: int, n: int, vol: float = 0.015) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 100 * np.cumprod(1 + rng.normal(0.0003, vol, n))


def _level(dates, rate: float = 0.0001) -> pd.Series:
    return rf.us_cash_level(pd.Series(rate, index=pd.DatetimeIndex(dates)))

# ---------------------------------------------------------------------------
# Period building
# ---------------------------------------------------------------------------

def test_period_building_from_close():
    d = pd.bdate_range("2000-01-03", "2002-12-31")
    close = _walk(0, len(d))
    df = _frame(d, close)
    s = rf.slice_close(df, "X", "2000-03-01", "2002-11-29")
    assert s.index[0] == _ts("2000-03-01") and s.index[-1] == _ts("2002-11-29")  # rows outside dropped
    p = rf.build_period("X", s, _level(pd.bdate_range("1999-01-01", "2003-12-31")))
    assert p.name == "X" and p.end == _ts("2002-11-29")
    assert p.index.iloc[0] == 1.0
    np.testing.assert_allclose(p.index.to_numpy(), s.to_numpy() / s.iloc[0])
    assert (p.stock.iloc[0] == 0.0).all()
    np.testing.assert_allclose(p.stock["price"].iloc[1:].to_numpy(), (s / s.shift(1) - 1).iloc[1:].to_numpy())
    assert (p.stock["price"] == p.stock["total"]).all()
    assert (p.stock["div_yield"] == 0.0).all()
    assert p.cash.index.equals(p.index.index) and p.cash.iloc[0] == 0.0


def test_file_starting_too_late_is_rejected():
    d = pd.bdate_range("2000-01-20", "2002-12-31")  # 19 days after the start date
    with pytest.raises(SystemExit, match="more than 10 days after"):
        rf.slice_close(_frame(d, _walk(1, len(d))), "X", "2000-01-01", "2002-12-31")


def test_file_ending_too_early_is_rejected():
    d = pd.bdate_range("2000-01-03", "2002-12-10")
    with pytest.raises(SystemExit, match="more than 10 days before"):
        rf.slice_close(_frame(d, _walk(2, len(d))), "X", "2000-01-03", "2002-12-31")


def test_start_within_ten_days_is_accepted():
    d = pd.bdate_range("2000-01-10", "2002-12-31")
    s = rf.slice_close(_frame(d, _walk(3, len(d))), "X", "2000-01-01", "2002-12-31")
    assert s.index[0] == _ts("2000-01-10")


def test_bad_closes_rejected():
    d = pd.bdate_range("2000-01-03", "2002-12-31")
    c = _walk(4, len(d))
    c[100] = -1.0
    with pytest.raises(SystemExit, match="non-positive"):
        rf.slice_close(_frame(d, c), "X", "2000-01-03", "2002-12-31")

# ---------------------------------------------------------------------------
# Cash alignment
# ---------------------------------------------------------------------------

RATE = 0.001


def test_skipped_us_day_earns_two_days_next_session():
    us = pd.bdate_range("2021-03-01", "2021-03-12")
    level = _level(us, RATE)
    mkt = us.drop(_ts("2021-03-03"))  # market closed on a US trading day (Wednesday)
    cash = rf.market_cash(mkt, level)
    assert cash.iloc[0] == 0.0
    assert cash.loc["2021-03-02"] == pytest.approx(RATE, rel=1e-12)
    assert cash.loc["2021-03-04"] == pytest.approx((1 + RATE) ** 2 - 1, rel=1e-12)


def test_market_session_on_us_holiday_earns_nothing():
    us = pd.bdate_range("2021-03-01", "2021-03-12").drop(_ts("2021-03-08"))  # US holiday Monday
    level = _level(us, RATE)
    mkt = pd.bdate_range("2021-03-01", "2021-03-12")                       # market open that Monday
    cash = rf.market_cash(mkt, level)
    assert cash.loc["2021-03-08"] == 0.0
    assert cash.loc["2021-03-09"] == pytest.approx(RATE, rel=1e-12)
    assert cash.loc["2021-03-05"] == pytest.approx(RATE, rel=1e-12)


def test_total_cash_growth_matches_us_growth():
    rng = np.random.default_rng(5)
    us = pd.bdate_range("2021-01-04", "2021-06-30")
    rates = pd.Series(rng.uniform(0, 0.0005, len(us)), index=us)
    level = rf.us_cash_level(rates)
    # market: drop some US days, add some non-US days (Saturdays), keep both endpoints on US days
    mkt = us.drop(us[5:200:7]).union(pd.DatetimeIndex(["2021-02-13", "2021-04-03"]))
    cash = rf.market_cash(mkt, level)
    a, b = mkt[0], mkt[-1]
    assert np.prod(1 + cash.to_numpy()) == pytest.approx(level.loc[b] / level.loc[a], rel=1e-12)
    assert cash.loc["2021-02-13"] == 0.0


def test_market_date_before_us_data_raises():
    us = pd.bdate_range("2021-03-01", "2021-03-12")
    with pytest.raises(SystemExit, match="before the first US"):
        rf.market_cash(pd.bdate_range("2021-02-25", "2021-03-10"), _level(us))

# ---------------------------------------------------------------------------
# Verdict logic
# ---------------------------------------------------------------------------

def _res(diff: float, win: bool = True) -> dict:
    return {"diff": diff, "win": win}


def test_five_wins_mean_at_threshold_passes():
    rows = [_res(0.003)] * 5 + [_res(0.003, False)] * 2
    v = rf.verdict(rows)
    assert v["wins"] == 5 and v["wins_ok"] and v["mean_ok"] and v["verdict"] == "PASS"


def test_four_wins_fails():
    rows = [_res(0.01)] * 4 + [_res(0.01, False)] * 3
    v = rf.verdict(rows)
    assert v["wins"] == 4 and not v["wins_ok"] and v["mean_ok"] and v["verdict"] == "FAIL"


def test_five_wins_with_low_mean_fails():
    rows = [_res(0.004)] * 5 + [_res(0.0, False), _res(-0.05, False)]  # one large negative market
    v = rf.verdict(rows)
    assert v["wins_ok"] and not v["mean_ok"] and v["mean_diff"] < 0.003 and v["verdict"] == "FAIL"


def _row(c: float, mdd: float) -> dict:
    return {"cagr_after_sale": c, "mdd": mdd}


def test_market_win_needs_both_conditions():
    r = rf.market_result(_row(0.05, -0.40), _row(0.0, -0.30))  # +5 pts but 10 points deeper
    assert r["return_ok"] and not r["drawdown_ok"] and not r["win"]
    r = rf.market_result(_row(0.002, -0.20), _row(0.0, -0.30))  # shallower but only +0.2 pts
    assert not r["return_ok"] and r["drawdown_ok"] and not r["win"]


def test_market_win_boundaries_inclusive():
    r = rf.market_result(_row(0.003, -0.30), _row(0.0, -0.25))  # exactly +0.3 pts, exactly 5 pts deeper
    assert r["diff"] == 0.003 and r["return_ok"] and r["drawdown_ok"] and r["win"]
    r = rf.market_result(_row(0.0029, -0.30), _row(0.0, -0.25))
    assert not r["win"]
    r = rf.market_result(_row(0.003, -0.3001), _row(0.0, -0.25))
    assert not r["win"]

# ---------------------------------------------------------------------------
# Holding equals a plain close-to-close calculation
# ---------------------------------------------------------------------------

def test_hold_row_matches_close_to_close():
    d = pd.bdate_range("2000-01-03", "2004-12-31")
    s = pd.Series(_walk(6, len(d), vol=0.02), index=d)
    p = rf.build_period("X", s, _level(d))
    paths = {"plain": rf.rule_path(p, "plain"), "halfway": rf.rule_path(p, "halfway")}
    d0 = rf.first_day(paths)
    hold = rf.rule_row(p, "hold", None, d0, rf.TAX_DECIDING)
    seg = s.loc[d0:]
    assert hold["cagr_pretax"] == pytest.approx(cagr(seg.iloc[-1] / seg.iloc[0], d0, seg.index[-1]), rel=1e-10)
    assert hold["mdd_pretax"] == pytest.approx(max_drawdown(seg), rel=1e-10)
    assert hold["mdd"] == pytest.approx(max_drawdown(seg), rel=1e-10)  # no dividends, no switches
    assert hold["switches"] == 0 and hold["share_in_stocks"] == 1.0

# ---------------------------------------------------------------------------
# End to end and gating (synthetic files in tmp_path only)
# ---------------------------------------------------------------------------

SYN_START, SYN_END, SYN_SPLIT = "2000-01-03", "2005-12-30", "2003-03-03"


def _synthetic_markets() -> dict:
    labels = ["Japan", "Canada", "UK", "Australia", "Hong Kong", "Germany", "France"]
    syms = ["^N225", "^GSPTSE", "^FTSE", "^AORD", "^HSI", "^GDAXI", "^FCHI"]
    return {k: (s, SYN_START) for k, s in zip(labels, syms)}


def write_synthetic(funds: Path, markets: dict) -> None:
    (funds / "foreign").mkdir(parents=True, exist_ok=True)
    us = pd.bdate_range("1999-06-01", SYN_END)
    rng = np.random.default_rng(99)
    pd.DataFrame({"Date": us, "mkt": rng.normal(0.0003, 0.01, len(us)), "rf": np.full(len(us), 0.0001)}).to_parquet(
        funds / rf.FRENCH_FILE, index=False)
    for i, (sym, _) in enumerate(markets.values()):
        # rows before the start and after the end (sliced away); a few US days missing (local holidays)
        d = pd.bdate_range("1999-09-01", "2006-03-31")
        d = d.drop(d[17::61])
        _frame(d, _walk(100 + i, len(d), vol=0.02)).to_parquet(funds / "foreign" / rf.file_name(sym), index=False)


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    markets = _synthetic_markets()
    monkeypatch.setattr(rf, "MARKETS", markets)
    monkeypatch.setattr(rf, "END", SYN_END)
    monkeypatch.setattr(rf, "SPLIT", SYN_SPLIT)
    monkeypatch.setattr(rf, "N_BOOT", 20)
    write_synthetic(tmp_path / "funds", markets)
    return tmp_path


def _args(tmp_path: Path) -> list[str]:
    return ["--funds-dir", str(tmp_path / "funds"), "--out-dir", str(tmp_path / "out")]


def _section(summary: str, heading: str) -> str:
    return summary.split(f"## {heading}\n", 1)[1].split("\n## ", 1)[0]


def test_end_to_end(synthetic):
    out = synthetic / "out"
    rf.main(_args(synthetic))
    for f in ("markets.csv", "split.csv", "decades.csv", "bootstrap.csv", "spells.csv", "opened.json", "summary.md"):
        assert (out / f).exists(), f
    m = pd.read_csv(out / "markets.csv")
    assert list(m["market"]) == list(rf.MARKETS)
    assert (m["end"] <= SYN_END).all() and (m["data_start"] == SYN_START).all()
    for k in ("halfway", "plain", "hold"):
        assert f"{k}_cagr_after_sale" in m.columns
    np.testing.assert_allclose(m["diff"], m["halfway_cagr_after_sale"] - m["plain_cagr_after_sale"])

    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert summary.startswith("# Buy-back rule `halfway` on foreign markets")
    table = [ln for ln in _section(summary, "Results by market").splitlines() if ln.startswith("|")]
    assert len(table) == 2 + len(rf.MARKETS)  # header, separator, one row per market
    assert "**Verdict: " in summary and "## Limits" in summary and "## Rules set before the run" in summary

    opened = json.loads((out / "opened.json").read_text(encoding="utf-8"))
    assert opened["settings"] == json.loads(json.dumps(rf.settings()))
    assert opened["settings"]["end"] == SYN_END and opened["settings"]["candidate"] == "halfway"
    assert opened["verdict"] in ("PASS", "FAIL") and opened["opened"] == opened["last_run"]

    split = pd.read_csv(out / "split.csv")
    assert set(split["market"]) == set(rf.MARKETS) and len(split) == 2 * len(rf.MARKETS)
    assert set(pd.read_csv(out / "decades.csv")["market"]) == set(rf.MARKETS)
    assert len(pd.read_csv(out / "bootstrap.csv")) == len(rf.MARKETS)


def test_rerun_same_settings_keeps_opened_date(synthetic):
    out = synthetic / "out"
    rf.main(_args(synthetic))
    opened = json.loads((out / "opened.json").read_text(encoding="utf-8"))
    opened["opened"] = "2000-01-01"
    (out / "opened.json").write_text(json.dumps(opened), encoding="utf-8")
    rf.main(_args(synthetic))
    again = json.loads((out / "opened.json").read_text(encoding="utf-8"))
    assert again["opened"] == "2000-01-01" and again["last_run"] != "2000-01-01"


def test_changed_settings_refused_and_nothing_overwritten(synthetic, monkeypatch, capsys):
    out = synthetic / "out"
    rf.main(_args(synthetic))
    before = {f: (out / f).read_bytes() for f in ("opened.json", "markets.csv", "summary.md")}
    monkeypatch.setattr(rf, "MIN_WINS", 4)
    with pytest.raises(SystemExit, match="different settings") as e:
        rf.main(_args(synthetic))
    assert e.value.code != 0
    assert {f: (out / f).read_bytes() for f in before} == before


def test_missing_french_file(synthetic):
    (synthetic / "funds" / rf.FRENCH_FILE).unlink()
    with pytest.raises(SystemExit, match="run scripts/fetch_french.py first"):
        rf.main(_args(synthetic))
    assert not (synthetic / "out").exists()


def test_missing_foreign_file(synthetic):
    (synthetic / "funds" / "foreign" / "_HSI.parquet").unlink()
    with pytest.raises(SystemExit, match=r"_HSI\.parquet: run scripts/fetch_foreign.py first"):
        rf.main(_args(synthetic))
    assert not (synthetic / "out").exists()


def test_refusal_exits_with_code_one_and_message(synthetic, monkeypatch):
    rf.main(_args(synthetic))
    monkeypatch.setattr(rf, "END", "2005-12-29")
    with pytest.raises(SystemExit) as e:
        rf.main(_args(synthetic))
    # SystemExit with a string: the interpreter prints it to stderr and exits with status 1, no traceback.
    assert isinstance(e.value.code, str) and "end" in e.value.code
