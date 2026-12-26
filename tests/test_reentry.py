"""Buy-back (re-entry) rules (src/fund_backtest.reentry_path / reentry_positions) and the gating of
scripts/reentry_test.py. Synthetic data only: no network, nothing read from or written to data/."""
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

from src.fund_backtest import RULES, reentry_path, reentry_positions, simulate_taxable, trend_positions  # noqa: E402

import reentry_test as rt  # noqa: E402


def _random_index(seed: int, n: int = 1500, start: str = "2000-01-03", vol: float = 0.015) -> pd.Series:
    rng = np.random.default_rng(seed)
    d = pd.bdate_range(start, periods=n)
    return pd.Series(100 * np.cumprod(1 + rng.normal(0.0003, vol, n)), index=d)


def _ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s)

# ---------------------------------------------------------------------------
# plain == trend_positions(month_end); shared start; no NA; no look-ahead
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("window", [5, 20, 200])
def test_plain_equals_month_end_trend_rule(seed, window):
    idx = _random_index(seed)
    pd.testing.assert_series_equal(reentry_positions(idx, "plain", window), trend_positions(idx, window, "month_end"))


@pytest.mark.parametrize("seed", range(3))
def test_all_rules_share_first_day_and_have_no_na_after_it(seed):
    idx = _random_index(10 + seed, vol=0.025)
    firsts = set()
    for rule in RULES:
        pos = reentry_positions(idx, rule, window=50, fast_window=20, lookback=60)
        first = pos.first_valid_index()
        firsts.add(first)
        assert pos.loc[:first].iloc[:-1].isna().all()
        assert not pos.loc[first:].isna().any()
    assert len(firsts) == 1


@pytest.mark.parametrize("rule", RULES)
def test_no_look_ahead(rule):
    rng = np.random.default_rng(8)
    idx = _random_index(8, n=700, vol=0.02)
    kw = dict(window=50, fast_window=20, lookback=60)
    base = reentry_positions(idx, rule, **kw)
    for t in range(60, 698, 37):
        changed = idx.copy()
        changed.iloc[t + 1:] *= rng.uniform(0.3, 3.0, len(idx) - t - 1)
        new = reentry_positions(changed, rule, **kw)
        pd.testing.assert_series_equal(new.iloc[:t + 2], base.iloc[:t + 2])


def test_unknown_rule_rejected():
    with pytest.raises(ValueError):
        reentry_positions(_random_index(0, n=300), "weekly")

# ---------------------------------------------------------------------------
# Hand-built V-shaped drop (window 20, fast 3, lookback 30)
# ---------------------------------------------------------------------------
# Rows (business days from 2021-01-04):
#   rows 0-19  Jan 04..Jan 29   100, 101, ..., 119       (row 19 = Jan 29, a check day)
#   rows 20-35 Feb 01..Feb 19   119 flat
#   rows 36-39 Feb 22..Feb 26   110, 100, 90, 80         (row 39 = Feb 26, a check day)
#   rows 40-48 Mar 01..Mar 11   75, 72, 70, 72, 75, 78, 85, 95, 100
#   rows 49-   Mar 12..         103, 106, ... (+3 a day; row 62 = Mar 31, a check day)
# Start: Jan 29 is the first check day with a 20-row average (109.5); 119 > 109.5 -> in from Feb 01.
# Sale: Feb 26 close 80 < sma(rows 20..39) = 114.2 -> out from Mar 01. low = 80, pre_high = max(rows 10..39) = 119.
# Low 70 on Mar 03 (row 42). Buy-back decisions:
#   ma50     Mar 04 (row 43): 72 > mean(72, 70, 72) = 71.33; sma = 104.85 -> probation; in from Mar 05.
#   bounce10 Mar 08 (row 45): 78 >= 70 * 1.1 = 77;          sma = 100.6  -> probation; in from Mar 09.
#   halfway  Mar 10 (row 47): 95 >= 70 + 0.5 * 49 = 94.5;   sma = 97.7   -> probation; in from Mar 11.
#   daily200 Mar 11 (row 48): 100 > sma = 96.75 (first close above it) -> in from Mar 12.
#   plain    Mar 31 (row 62): month-end close above the average -> in from Apr 01.
# The probation rules end probation on Mar 31 (check day, close above the average).

def _v_shape(extra: list[float] | None = None, n: int = 100) -> pd.Series:
    v = list(range(100, 120)) + [119] * 16 + [110, 100, 90, 80] + [75, 72, 70, 72, 75, 78, 85, 95, 100]
    if extra is not None:
        v = v[:43] + extra
    while len(v) < n:
        v.append(v[-1] + 3)
    return pd.Series(np.array(v[:n], dtype=float), index=pd.bdate_range("2021-01-04", periods=n))


VKW = dict(window=20, fast_window=3, lookback=30)


def _first_true_after(pos: pd.Series, after: str) -> pd.Timestamp:
    p = pos.loc[_ts(after):].astype(bool)
    return p[p].index[0]


def test_v_shape_sale_and_start():
    idx = _v_shape()
    for rule in RULES:
        path = reentry_path(idx, rule, **VKW)
        assert path["position"].first_valid_index() == _ts("2021-02-01")
        assert path["position"].loc["2021-02-01":"2021-02-26"].all()  # in through the sale fill's eve
        assert path.loc["2021-02-26", "event"] == "sell"
        assert not path.loc["2021-03-01", "position"]                 # sold at the close of Mar 01
        assert path.loc["2021-02-26", "low"] == 80 and path.loc["2021-02-26", "pre_high"] == 119
        assert path.loc["2021-03-03", "low"] == 70


@pytest.mark.parametrize("rule, decision, fill, event", [
    ("ma50", "2021-03-04", "2021-03-05", "buy_probation"),
    ("bounce10", "2021-03-08", "2021-03-09", "buy_probation"),
    ("halfway", "2021-03-10", "2021-03-11", "buy_probation"),
    ("daily200", "2021-03-11", "2021-03-12", "buy"),
    ("plain", "2021-03-31", "2021-04-01", "buy"),
])
def test_v_shape_buy_back_day(rule, decision, fill, event):
    path = reentry_path(_v_shape(), rule, **VKW)
    assert path.loc[decision, "event"] == event
    assert _first_true_after(path["position"], "2021-03-01") == _ts(fill)
    assert not path["position"].loc["2021-03-01":decision].any()
    assert path["position"].loc[fill:].all()  # no stop-out in this series
    if event == "buy_probation":
        assert (path["state"].loc[fill:"2021-03-31"] == "probation").all()
        assert path.loc["2021-03-31", "event"] == "probation_end"
        assert path.loc["2021-04-01", "state"] == "in"

# ---------------------------------------------------------------------------
# Probation
# ---------------------------------------------------------------------------

def test_probation_stop_out_sells_next_day_and_tracks_new_low():
    # Same as the V-shape up to Mar 03 (low 70); ma50 buys on probation Mar 04 (row 43, 72).
    # Mar 05: 75 (stay). Mar 08: 69 < low 70 -> stop-out decided Mar 08, out from Mar 09, low = 69.
    idx = _v_shape(extra=[72, 75, 69, 69.5, 69.2])
    path = reentry_path(idx, "ma50", **VKW)
    assert path.loc["2021-03-04", "event"] == "buy_probation"
    assert path["position"].loc["2021-03-05":"2021-03-08"].all()
    assert path.loc["2021-03-08", "event"] == "stop_out"
    assert not path.loc["2021-03-09", "position"]
    assert path.loc["2021-03-08", "low"] == 69
    assert path.loc["2021-03-08", "pre_high"] == 119  # unchanged by the stop-out


def test_probation_month_end_below_average_does_not_sell():
    # ma50 buys on probation Mar 04 (72). Then a slow slide 76 -> 71 over Mar 05..Mar 31 (19 rows),
    # never below the low of 70. Mar 31 is a check day with the close (71) below its 20-row average:
    # a normal holding would sell, probation does not. April rises again.
    slide = list(np.linspace(76, 71, 19))
    idx = _v_shape(extra=[72] + slide)
    path = reentry_path(idx, "ma50", **VKW)
    sma = idx.rolling(20).mean()
    assert idx.loc["2021-03-31"] < sma.loc["2021-03-31"]
    assert path.loc["2021-03-31", "event"] == ""
    assert path["position"].loc["2021-03-05":"2021-04-01"].all()
    assert path.loc["2021-04-01", "state"] == "probation"
    # The plain rule (sale on Feb 26) is still out over the same days.
    assert not reentry_positions(idx, "plain", **VKW).loc["2021-03-01":"2021-04-01"].any()


def test_bounce10_after_stop_out_measures_from_new_low():
    # low 70 (Mar 03). Mar 04: 77 >= 77 -> bounce10 buys on probation (sma 105.1), in from Mar 05.
    # Mar 05: 74. Mar 08: 68 < 70 -> stop-out, out from Mar 09, new low 68 (threshold 74.8).
    # Mar 09: 72. Mar 10: 74.5 < 74.8: no buy. Mar 11: 75 >= 74.8 = new low x 1.1 (but < 77 = old low x 1.1)
    # -> buy on probation decided Mar 11, in from Mar 12.
    idx = _v_shape(extra=[77, 74, 68, 72, 74.5, 75])
    path = reentry_path(idx, "bounce10", **VKW)
    assert path.loc["2021-03-04", "event"] == "buy_probation"
    assert path.loc["2021-03-08", "event"] == "stop_out"
    assert path.loc["2021-03-10", "event"] == ""
    assert path.loc["2021-03-11", "event"] == "buy_probation"
    assert not path["position"].loc["2021-03-09":"2021-03-11"].any()
    assert path.loc["2021-03-12", "position"]

# ---------------------------------------------------------------------------
# daily200 vs plain
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(5))
def test_daily200_never_buys_back_later_than_plain(seed):
    idx = _random_index(20 + seed, n=2500, vol=0.02)
    p = reentry_positions(idx, "plain", window=50)
    d = reentry_positions(idx, "daily200", window=50)
    first = p.first_valid_index()
    p, d = p.loc[first:].astype(bool), d.loc[first:].astype(bool)
    # Whenever plain is in, daily200 is in; so in every plain out-spell daily200 is back no later.
    assert not (p & ~d).any()
    assert (d & ~p).any()  # and it does differ somewhere


def test_strategy_returns_compound_to_pretax_simulator():
    idx = _random_index(3, n=900, vol=0.02)
    d = idx.index
    ret = idx.pct_change().fillna(0.0)
    cash = pd.Series(0.0001, index=d)
    pos = reentry_positions(idx, "bounce10", window=50).dropna().astype(bool)
    r = rt.strategy_returns(ret, cash, pos, 2.0)
    sl = pos.index
    res = simulate_taxable(ret.loc[sl], pd.Series(0.0, index=sl), cash.loc[sl], pos, 0.0, 0.0, 2.0)
    np.testing.assert_allclose((1 + r).cumprod().to_numpy(), res.equity.iloc[1:].to_numpy())

# ---------------------------------------------------------------------------
# Runner gating (synthetic files in tmp_path only)
# ---------------------------------------------------------------------------

def _frame(dates, close):
    return pd.DataFrame({"Date": dates, "Close": close, "Adj Close": close, "Dividends": np.zeros(len(dates))})


def write_synthetic_funds(funds: Path, seed: int = 0) -> None:
    funds.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("1988-01-04", "1996-12-31")
    etf_from = _ts("1992-01-02")
    for etf, fund, mu, vol in (("VTI", "VTSMX", 0.0004, 0.012), ("VXUS", "VGTSX", 0.0002, 0.012),
                               ("BND", "VBMFX", 0.0002, 0.003)):
        close = 100 * np.cumprod(1 + rng.normal(mu, vol, len(dates)))
        _frame(dates, close).to_parquet(funds / f"{fund}.parquet", index=False)
        m = dates >= etf_from
        _frame(dates[m], close[m] / close[m][0] * 50).to_parquet(funds / f"{etf}.parquet", index=False)
    _frame(dates, np.full(len(dates), 4.0)).to_parquet(funds / "_IRX.parquet", index=False)


def write_synthetic_french(funds: Path, seed: int = 1) -> None:
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("1926-07-01", "1993-03-31")  # runner uses rows up to 1993-02-26 only
    pd.DataFrame({"Date": d, "mkt": rng.normal(0.0003, 0.011, len(d)), "rf": np.full(len(d), 0.0001)}).to_parquet(
        funds / rt.FRENCH_FILE, index=False)


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def _args(tmp_path: Path, *flags: str) -> list[str]:
    return [*flags, "--funds-dir", str(tmp_path / "funds"), "--out-dir", str(tmp_path / "out")]


def test_open_holdout_refused_without_selection(tmp_path):
    with pytest.raises(SystemExit, match="selection.json is missing"):
        rt.main(_args(tmp_path, "--open-holdout"))
    assert not (tmp_path / "out" / "holdout_opened.json").exists()


def test_open_holdout_refused_when_candidate_is_null(tmp_path):
    _write_json(tmp_path / "out" / "selection.json", {"candidate": None})
    (tmp_path / "funds").mkdir()
    write_synthetic_french(tmp_path / "funds")
    with pytest.raises(SystemExit, match="no candidate"):
        rt.main(_args(tmp_path, "--open-holdout"))
    assert not (tmp_path / "out" / "holdout_opened.json").exists()


def test_open_holdout_refused_without_french_file(tmp_path):
    _write_json(tmp_path / "out" / "selection.json", {"candidate": "daily200"})
    (tmp_path / "funds").mkdir()
    with pytest.raises(SystemExit, match="fetch_french.py"):
        rt.main(_args(tmp_path, "--open-holdout"))
    assert not (tmp_path / "out" / "holdout_opened.json").exists()


def test_second_opening_with_different_candidate_refused(tmp_path):
    _write_json(tmp_path / "out" / "selection.json", {"candidate": "ma50"})
    _write_json(tmp_path / "out" / "holdout_opened.json", {"candidate": "bounce10", "opened": "2026-12-11"})
    (tmp_path / "funds").mkdir()
    write_synthetic_french(tmp_path / "funds")
    with pytest.raises(SystemExit, match="already opened"):
        rt.main(_args(tmp_path, "--open-holdout"))
    assert json.loads((tmp_path / "out" / "holdout_opened.json").read_text())["candidate"] == "bounce10"


@pytest.mark.parametrize("opened", [None, {"candidate": "ma50", "verdict": "FAIL — parked"}])
def test_detail_refused_without_recorded_pass(tmp_path, opened):
    _write_json(tmp_path / "out" / "selection.json", {"candidate": "ma50"})
    if opened is not None:
        _write_json(tmp_path / "out" / "holdout_opened.json", opened)
    with pytest.raises(SystemExit, match="recorded PASS"):
        rt.main(_args(tmp_path, "--detail"))


def test_all_stages_end_to_end_on_synthetic_data(tmp_path, monkeypatch):
    monkeypatch.setattr(rt, "N_BOOT", 20)
    funds, out = tmp_path / "funds", tmp_path / "out"
    write_synthetic_funds(funds)
    rt.main(_args(tmp_path))
    sel = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    table = pd.read_csv(out / "selection.csv")
    assert list(table["rule"]) == [*RULES, "hold"]
    assert len(set(table["start"])) == 1 and sel["d0"] == table["start"].iloc[0]
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert summary.startswith("# Buy-back rule test") and "## Rules set before the run" in summary
    assert "## Stage 1" in summary and "## Stage 2" not in summary

    if sel["candidate"] is None:  # synthetic data may park; force a candidate to exercise the later stages
        sel["candidate"] = "bounce10"
        _write_json(out / "selection.json", sel)
    write_synthetic_french(funds)
    rt.main(_args(tmp_path, "--open-holdout"))
    opened = json.loads((out / "holdout_opened.json").read_text(encoding="utf-8"))
    hold = pd.read_csv(out / "holdout.csv")
    assert list(hold["rule"]) == [sel["candidate"], "plain", "hold"]  # only the candidate is run
    assert hold["end"].iloc[0] == rt.HOLDOUT_END
    assert opened["candidate"] == sel["candidate"] and len(opened["criteria"]) == 3

    # Re-opening with the same candidate is allowed and keeps the original opened date.
    opened["opened"] = "2000-01-01"
    _write_json(out / "holdout_opened.json", opened)
    rt.main(_args(tmp_path, "--open-holdout"))
    assert json.loads((out / "holdout_opened.json").read_text(encoding="utf-8"))["opened"] == "2000-01-01"

    if not json.loads((out / "holdout_opened.json").read_text(encoding="utf-8"))["verdict"] == "PASS":
        opened = json.loads((out / "holdout_opened.json").read_text(encoding="utf-8"))
        opened["verdict"] = "PASS"  # synthetic: force the gate open to exercise the detail stage
        _write_json(out / "holdout_opened.json", opened)
    rt.main(_args(tmp_path, "--detail"))
    for k in ("spells", "decades", "sensitivity", "bootstrap", "mix"):
        assert (out / f"detail_{k}.csv").exists()
    sens = pd.read_csv(out / "detail_sensitivity.csv")
    assert set(sens["period"]) == {"seen", "unseen"}
    assert set(sens.loc[sens["period"] == "unseen", "tax"]) == {"24/15", "pre-tax"}
    assert len(sens[sens["period"] == "seen"]["tax"].unique()) == 4
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "## Stage 2: unseen test" in summary and "## Detail" in summary and "### Still untested" in summary
