"""Offline tests for experiments/crypto_carry_4h_v1 (no network, no real data, CPU only)."""

from __future__ import annotations

import dataclasses
import io
import subprocess
import zipfile
from pathlib import Path
from urllib.parse import unquote

import httpx
import numpy as np
import pandas as pd
import pytest

from experiments.crypto_carry_4h_v1 import check_parity
from experiments.crypto_carry_4h_v1 import fetch_data as fd
from experiments.crypto_carry_4h_v1 import panel as pnl
from experiments.crypto_carry_4h_v1 import run_sweep as rs
from experiments.crypto_carry_4h_v1 import spec as sp
from src.research.validation import enforce_holdout_vault

H4 = pd.Timedelta(hours=4)
FAR = pd.Timestamp("2025-11-01", tz="UTC")


def _ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def _bars(start: str, n_bars: int, price: float = 100.0) -> pd.DataFrame:
    times = pd.date_range(start, periods=n_bars, freq="4h", tz="UTC")
    return pd.DataFrame(
        {
            "open_time": times,
            "close": price + np.arange(n_bars, dtype=float),
            "quote_volume": 1e6,
            "count": 10.0,
            "taker_buy_quote_volume": 5e5,
        }
    )


def _funding(times: list[str], rates: list[float], hours: list[float] | None = None) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "time": [_ts(t) for t in times],
            "interval_hours": hours or [8.0] * len(times),
            "rate": rates,
        }
    )


def _every_8h(start: str, end: str, rate: float = 0.0) -> pd.DataFrame:
    times = pd.date_range(start, end, freq="8h", tz="UTC")
    return pd.DataFrame({"time": times, "interval_hours": 8.0, "rate": rate})


def _premium(bars: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"open_time": bars["open_time"], "close": 0.001})


def _days(bars: pd.DataFrame, funding: pd.DataFrame, data_end: pd.Timestamp = FAR) -> pd.DataFrame:
    out = pnl.build_symbol_days("AAAUSDT", bars, _premium(bars), funding, data_end)
    return out.set_index("timestamp")


def _close_at(bars: pd.DataFrame, when: str) -> float:
    """Price at T = close of the bar that ends at T."""
    return float(bars.loc[bars["open_time"] == _ts(when) - H4, "close"].iloc[0])


# --- Entry, exit, funding -------------------------------------------------------------------


def test_entry_exit_and_funding_boundaries_by_hand() -> None:
    bars = _bars("2024-01-01", 24)
    funding = _every_8h("2023-12-31 16:00", "2024-01-04 16:00")
    rates = {
        "2024-01-02 16:00": 0.5,  # Exactly T1: excluded.
        "2024-01-03 00:00": 0.001,
        "2024-01-03 08:00": 0.002,
        "2024-01-03 16:00": 0.004,  # Exactly T2: included.
        "2024-01-04 00:00": 0.25,
    }
    for when, rate in rates.items():
        funding.loc[funding["time"] == _ts(when), "rate"] = rate

    row = _days(bars, funding).loc[_ts("2024-01-01")]

    entry, exit_ = _close_at(bars, "2024-01-02 16:00"), _close_at(bars, "2024-01-03 16:00")
    assert (entry, exit_) == (109.0, 115.0)
    expected = exit_ / entry - 1.0 - 0.007
    assert row["fwd_return"] == pytest.approx(expected)
    assert row["realized_return"] == pytest.approx(expected)
    assert row["close"] == 105.0  # Last bar of day D.
    assert row["quote_volume"] == 6e6
    assert row["funding_1d"] == 0.0  # The 16:00 settlement on 2023-12-31 belongs to that day.
    assert row["bars_1d"] == 6


def test_missing_settlement_is_not_summed_as_zero() -> None:
    bars = _bars("2024-01-01", 30)
    funding = _every_8h("2023-12-31 16:00", "2024-01-05 16:00", rate=0.001)
    holed = funding.loc[funding["time"] != _ts("2024-01-03 08:00")]

    out = _days(bars, holed)
    row = out.loc[_ts("2024-01-01")]

    assert np.isnan(row["fwd_return"])
    move = _close_at(bars, "2024-01-03 16:00") / _close_at(bars, "2024-01-02 16:00") - 1.0
    assert row["realized_return"] == pytest.approx(move - 0.002)  # Less the known funding.


@pytest.mark.parametrize(
    ("times", "hours", "complete"),
    [
        (["00:00", "08:00", "12:00", "16:00"], [8, 8, 4, 4], True),  # 8h -> 4h
        (["00:00", "04:00", "08:00", "16:00"], [4, 4, 4, 8], True),  # 4h -> 8h
        (["08:00", "12:00", "13:00", "14:00", "15:00", "16:00"], [4, 4, 1, 1, 1, 1], True),
        (["08:00", "12:00", "13:00", "16:00"], [4, 4, 1, 1], False),  # Hourly coin, hours missing.
        (["00:00", "08:00"], [8, 8], False),  # Nothing after the window although one was due.
    ],
)
def test_coverage_follows_the_coins_own_cadence(times: list[str], hours: list[float], complete: bool) -> None:
    funding = _funding([f"2024-01-01 {t}" for t in times], [0.001] * len(times), [float(h) for h in hours])
    start = np.array([_ts("2024-01-01 08:00").value])
    end = np.array([_ts("2024-01-01 16:00").value])

    _, ok = pnl.FundingBook(funding).window(start, end)

    assert bool(ok[0]) is complete


def test_a_missing_funding_month_makes_labels_missing() -> None:
    bars = _bars("2024-01-30", 36)
    funding = _every_8h("2024-01-29 16:00", "2024-01-31 16:00", rate=0.001)

    out = _days(bars, funding)

    assert np.isnan(out.loc[_ts("2024-02-01"), "fwd_return"])


def test_delisting_uses_the_last_close_after_entry() -> None:
    bars = _bars("2024-01-01", 24).iloc[:14]  # Last bar closes 2024-01-03 08:00.
    funding = _every_8h("2023-12-31 16:00", "2024-01-03 08:00", rate=0.001)

    out = _days(bars, funding)
    row = out.loc[_ts("2024-01-01")]

    assert np.isnan(row["fwd_return"])
    move = _close_at(bars, "2024-01-03 08:00") / _close_at(bars, "2024-01-02 16:00") - 1.0
    assert row["realized_return"] == pytest.approx(move - 0.002)
    assert np.isnan(out.loc[_ts("2024-01-03"), "realized_return"])  # No entry price.


def test_gap_exits_at_the_first_close_within_five_days() -> None:
    full = _bars("2024-01-01", 72)
    funding = _every_8h("2023-12-31 16:00", "2024-01-13 00:00")
    halt = (full["open_time"] >= _ts("2024-01-03 08:00")) & (full["open_time"] < _ts("2024-01-06"))
    long_halt = (full["open_time"] >= _ts("2024-01-03 08:00")) & (full["open_time"] < _ts("2024-01-10"))

    short = _days(full.loc[~halt], funding).loc[_ts("2024-01-01")]
    long_ = _days(full.loc[~long_halt], funding).loc[_ts("2024-01-01")]

    entry = _close_at(full, "2024-01-02 16:00")
    assert np.isnan(short["fwd_return"])
    assert short["realized_return"] == pytest.approx(_close_at(full, "2024-01-06 04:00") / entry - 1.0)
    assert long_["realized_return"] == pytest.approx(_close_at(full, "2024-01-03 08:00") / entry - 1.0)


def test_long_halt_restarts_the_coin_as_a_new_listing() -> None:
    name = "SYN00USDT"
    bars, premium, funding = pnl.synthetic_inputs(3, 80)[name]
    day = (bars["open_time"] - bars["open_time"].min()) / pd.Timedelta(days=1)
    data_end = bars["open_time"].max() + pnl.BAR
    after = bars.loc[day >= 46].assign(close=lambda b: b["close"] * 0.02)  # Redenominated.

    relisted = pd.concat([bars.loc[day < 40], after], ignore_index=True)
    out = pnl.build_symbol_days(name, relisted, premium, funding, data_end)
    fresh = pnl.build_symbol_days(name, after, premium, funding, data_end)

    assert list(out["symbol"].unique()) == ["SYN00-USD", "SYN00-USD.2"]
    assert set(pnl.base_symbol(out["symbol"])) == {"SYN00-USD"}
    second = out.loc[out["symbol"] == "SYN00-USD.2"].reset_index(drop=True)
    pd.testing.assert_frame_equal(second.drop(columns="symbol"), fresh.drop(columns="symbol"))
    assert out["realized_return"].abs().max() < 0.5  # Nothing is booked across the break.

    short_gap = pd.concat([bars.loc[day < 40], bars.loc[day >= 44]], ignore_index=True)
    kept = pnl.build_symbol_days(name, short_gap, premium, funding, data_end)
    assert kept["symbol"].nunique() == 1


def test_window_past_the_data_end_has_no_return_and_later_data_is_refused() -> None:
    end = _ts("2024-01-05")
    bars = _bars("2024-01-01", 24)
    funding = _every_8h("2023-12-31 16:00", "2024-01-04 16:00")

    out = _days(bars, funding, data_end=end)

    assert np.isfinite(out.loc[_ts("2024-01-02"), "fwd_return"])  # T2 = 01-04 16:00.
    for day in ("2024-01-03", "2024-01-04"):
        assert np.isnan(out.loc[_ts(day), "fwd_return"])
        assert np.isnan(out.loc[_ts(day), "realized_return"])
    with pytest.raises(ValueError, match="at or after"):
        _days(_bars("2024-01-01", 25), funding, data_end=end)


# --- Causality and labels -------------------------------------------------------------------


def test_bars_after_the_signal_time_do_not_change_row_d() -> None:
    inputs = pnl.synthetic_inputs(n_symbols=12, n_days=80)
    cut = _ts("2024-02-20")  # Row D = 2024-02-19.

    def build(perturb: bool) -> pd.DataFrame:
        frames = []
        for name, (bars, premium, funding) in inputs.items():
            bars, premium, funding = bars.copy(), premium.copy(), funding.copy()
            if perturb:
                later = bars["open_time"] >= cut
                for column in ("close", "quote_volume", "count", "taker_buy_quote_volume"):
                    bars.loc[later, column] *= 3.7
                premium.loc[premium["open_time"] >= cut, "close"] += 9.0
                funding.loc[funding["time"] >= cut, "rate"] += 9.0
            frames.append(pnl.build_symbol_days(name, bars, premium, funding, FAR))
        return pnl.sort_panel(frames)

    spec = sp.CryptoCarry4hSpec()
    config = spec.default_configs()[0]
    results = []
    for perturb in (False, True):
        panel = sp.attach_causal_risk_columns(build(perturb))
        panel = sp.attach_causal_btc_betas(panel, windows=(30,))
        features = spec.compute_features(panel, config)
        before = panel["timestamp"] < cut
        raw = panel.loc[before].drop(columns=["fwd_return", "realized_return"])
        results.append((raw, features.loc[before]))

    pd.testing.assert_frame_equal(results[0][0], results[1][0])
    pd.testing.assert_frame_equal(results[0][1], results[1][1])
    assert set(sp.ALL_FEATURES) <= set(results[0][1].columns)
    assert len(sp.ALL_FEATURES) == 24


def test_no_dev_label_reaches_the_holdout() -> None:
    config = sp.CryptoCarry4hSpec().default_configs()[0]
    assert config.holdout_start == "2025-11-01"
    assert config.resolved_label_horizon_bars == 2
    frames = [
        pnl.build_symbol_days(n, *f, _ts("2025-11-20"))
        for n, f in pnl.synthetic_inputs(n_symbols=3, n_days=60, start="2025-09-20").items()
    ]
    dev, _ = enforce_holdout_vault(
        pnl.sort_panel(frames), config.holdout_start, label_horizon_bars=config.resolved_label_horizon_bars
    )

    labelled = dev.loc[dev["fwd_return"].notna() | dev["realized_return"].notna(), "timestamp"]
    assert labelled.max() == _ts("2025-10-29")
    assert (labelled + pnl.EXIT_OFFSET < _ts("2025-11-01")).all()


# --- Models ---------------------------------------------------------------------------------


def _training_data(n_days: int = 12, n_coins: int = 14) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    rng = np.random.default_rng(3)
    days = np.repeat(np.arange(n_days), n_coins)
    X = pd.DataFrame(rng.normal(size=(len(days), len(sp.ALL_FEATURES))), columns=list(sp.ALL_FEATURES))
    X[sp.ELIGIBLE_COL] = 1.0
    X[sp.DAY_COL] = days
    X[sp.HEDGE_READY_COL] = (np.arange(len(days)) % n_coins == 0).astype(float)
    y = pd.Series(rng.normal(size=len(days)))
    test = X.loc[days >= n_days - 2].copy()
    return X, y, test


def _smoke_config(name: str):
    configs = sp.CryptoCarry4hSpec().default_configs(smoke=True)
    return next(c for c in configs if c.params["name"] == name)


def test_qid_groups_line_up_with_days_and_small_days_are_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    import xgboost as xgb

    X, y, test = _training_data()
    X.loc[(X[sp.DAY_COL] == 0) & (X.index % 14 >= 6), sp.ELIGIBLE_COL] = 0.0  # 6 < 10 names.
    X = X.sample(frac=1.0, random_state=1)  # Order must not matter.
    y = y.loc[X.index]
    captured: list[dict] = []
    real = xgb.DMatrix

    def spy(data, *args, **kwargs):
        if "qid" in kwargs:
            captured.append({"data": data, **kwargs})
        return real(data, *args, **kwargs)

    monkeypatch.setattr(xgb, "DMatrix", spy)
    sp.CryptoCarry4hSpec().fit_predict(X, y, test, _smoke_config("xgb_rank"))

    qid, label, data = captured[0]["qid"], captured[0]["label"], captured[0]["data"]
    assert (np.diff(qid) >= 0).all()
    assert 0 not in qid
    assert data.shape[1] == len(sp.ALL_FEATURES)  # The day column is not a feature.
    for day in np.unique(qid):
        rows = np.flatnonzero(qid == day)
        # Match each training row back to its source row by its first feature.
        source = X.set_index(sp.ALL_FEATURES[0]).loc[data[rows, 0]]
        assert (source[sp.DAY_COL] == day).all()
        returns = y.loc[X.index[X[sp.ALL_FEATURES[0]].isin(data[rows, 0])]]
        returns = returns.set_axis(X.loc[returns.index, sp.ALL_FEATURES[0]]).loc[data[rows, 0]]
        order = np.argsort(returns.to_numpy())
        assert (np.diff(label[rows][order]) >= 0).all()
        assert set(label[rows]) == {0, 1, 2, 3, 4}


def test_same_seed_gives_the_same_scores() -> None:
    X, y, test = _training_data()
    spec = sp.CryptoCarry4hSpec()
    first = spec.fit_predict(X, y, test, _smoke_config("xgb_rank"))
    second = spec.fit_predict(X, y, test, _smoke_config("xgb_rank"))

    pd.testing.assert_series_equal(first, second)
    assert first.notna().all() and first.nunique() > 1
    assert ((first > 0) & (first <= 1)).all()


@pytest.mark.parametrize("name", ["ridge_rank", "xgb_rank"])
def test_too_little_training_data_raises(name: str) -> None:
    X, y, test = _training_data()
    with pytest.raises(ValueError, match="training rows"):
        sp.CryptoCarry4hSpec().fit_predict(X.iloc[:28], y.iloc[:28], test, _smoke_config(name))


def test_missing_hedge_on_a_scored_day_raises() -> None:
    X, y, test = _training_data()
    test.loc[test[sp.DAY_COL] == 11, sp.HEDGE_READY_COL] = 0.0
    with pytest.raises(ValueError, match="BTC-USD lacks"):
        sp.CryptoCarry4hSpec().fit_predict(X, y, test, _smoke_config("fixed_carry_taker"))


def test_missing_cuda_is_an_error_not_a_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    import xgboost as xgb

    sp.require_cuda.cache_clear()
    monkeypatch.setattr(xgb, "build_info", lambda: {"USE_CUDA": False})
    X, y, test = _training_data()
    cfg = _smoke_config("xgb_rank")
    cfg = dataclasses.replace(cfg, params={**cfg.params, "device": "cuda"})
    with pytest.raises(RuntimeError, match="CUDA"):
        sp.CryptoCarry4hSpec().fit_predict(X, y, test, cfg)


def test_shuffle_keeps_each_days_labels() -> None:
    _, y, _ = _training_data()
    days = pd.Series(np.repeat(np.arange(12), 14))
    shuffled = sp.shuffle_within_day(y, days)

    assert not shuffled.equals(y)
    for day in range(12):
        np.testing.assert_allclose(np.sort(shuffled[days == day]), np.sort(y[days == day]))


@pytest.mark.parametrize(
    ("pairing", "symmetric"),
    [({}, True), ({"lambdarank_pair_method": "topk", "lambdarank_num_pair_per_sample": 20}, False)],
)
def test_flipping_noise_labels_flips_the_scores(pairing: dict[str, object], symmetric: bool) -> None:
    """A ranker that treats both ends alike has no label-independent tilt; "topk" fails (amendment 1)."""
    rng = np.random.default_rng(0)
    days = pd.Series(np.repeat(np.arange(150), 80))
    X, X_test = rng.uniform(-1, 1, (len(days), 6)), rng.uniform(-1, 1, (len(days), 6))
    noise = pd.Series(rng.normal(size=len(days)))
    config = next(c for c in sp.CryptoCarry4hSpec().default_configs() if c.params["name"] == sp.PRIMARY_TRIAL)
    config = dataclasses.replace(config, params={**config.params, "device": "cpu", "rounds": 100, "xgb": pairing})
    scores, flipped = (sp._xgb_rank(X, y, days, X_test, days, config) for y in (noise, -noise))
    correlation = np.corrcoef(scores, flipped)[0, 1]
    assert (correlation < -0.7) == symmetric, correlation


def test_trials_are_the_registered_three() -> None:
    configs = sp.CryptoCarry4hSpec().default_configs()
    assert [c.params["name"] for c in configs] == ["fixed_carry_taker", "ridge_rank", "xgb_rank"]
    for c in configs:
        assert (c.purge_bars, c.embargo_bars, c.n_splits, c.min_train_periods) == (3, 2, 5, 365)
        assert (c.tranche_days, c.top_frac, c.fee_bps, c.spread_bps) == (3, 0.2, 5.0, 5.0)
        assert (c.target_vol_ann, c.vol_target_lag, c.beta_hedge_cap) == (0.15, 1, 0.75)
    assert sp.CryptoCarry4hSpec.merge_script.endswith("run_sweep.py")


# --- Sweep ----------------------------------------------------------------------------------


def test_btc_only_hedges_in_the_outside_universe_check() -> None:
    cfg = sp.CryptoCarry4hSpec().default_configs()[0]
    rng = np.random.default_rng(5)
    rows = []
    for t, day in enumerate(pd.date_range("2024-01-01", periods=40, freq="D", tz="UTC")):
        for i, symbol in enumerate(["BTC-USD", "ETH-USD", *[f"SYN{i:02d}-USD" for i in range(11)]]):
            rows.append(
                {
                    "timestamp": day,
                    "symbol": symbol,
                    # BTC would top the ranking if it kept its own score.
                    "score": 100.0 if symbol == "BTC-USD" else float(rng.normal()),
                    "realized_return": float(rng.normal(0, 0.02)),
                    "raw_vol_20d": 0.03,
                    "long_distress_blocked": False,
                    "btc_beta_30d": 1.0 if symbol == "BTC-USD" else 1.3,
                }
            )
    scored = pd.DataFrame(rows)

    subset = rs.outside_universe(scored)
    _, weights = rs.portfolio(subset, cfg, 365.0)

    assert "ETH-USD" not in set(subset["symbol"])  # One of the original 56.
    hedge = weights.loc[weights["symbol"] == "BTC-USD"]
    np.testing.assert_allclose(hedge["target_weight"], hedge["btc_hedge_weight"])
    rs.assert_hedge_only(weights)
    _, full = rs.portfolio(scored, cfg, 365.0)
    with pytest.raises(RuntimeError, match="picked for a bucket"):
        rs.assert_hedge_only(full)


def test_btc_stays_out_of_the_long_bucket_when_a_crash_blocks_most_coins() -> None:
    cfg = sp.CryptoCarry4hSpec().default_configs()[0]
    symbols = ["BTC-USD", *[f"SYN{i:02d}-USD" for i in range(12)]]
    scored = pd.DataFrame(
        [
            {
                "timestamp": day, "symbol": s, "score": float(i), "realized_return": 0.001 * (i - 6),
                "raw_vol_20d": 0.03, "btc_beta_30d": 1.0,
                # Only the lowest-scored coin is still allowed long; BTC's median beats it.
                "long_distress_blocked": s not in ("BTC-USD", "SYN00-USD"),
            }
            for day in pd.date_range("2024-01-01", periods=10, freq="D", tz="UTC")
            for i, s in enumerate(symbols)
        ]
    )

    _, weights = rs.portfolio(rs.outside_universe(scored), cfg, 365.0)

    rs.assert_hedge_only(weights)


def test_decision_gates_need_every_condition_and_nan_fails() -> None:
    good = (1.6, -0.2, 0.96, 2.5, 0.3, 0.4)
    assert all(g[3] for g in rs.decision_gates(*good))
    for i, bad in enumerate((1.4, -0.36, 0.9, 1.9, 0.0, -0.1)):
        values = list(good)
        values[i] = bad
        assert [g[3] for g in rs.decision_gates(*values)].count(False) == 1
        values[i] = float("nan")
        assert not rs.decision_gates(*values)[i][3]


def test_smoke_run_writes_outputs_and_shuffle_check_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = sp.CryptoCarry4hSpec(require_prereg=False)
    rs.run(spec, tmp_path / "out", smoke=True)

    board = pd.read_csv(tmp_path / "out" / "leaderboard.csv")
    assert len(board) == 3 and (board["n_trials_merged"] == 36).all()
    checks = pd.read_csv(tmp_path / "out" / "robustness.csv")
    assert {"cost_2x", "outside_56", "yearly_net_return", "coins_per_day", "paired_nw_t"} <= set(checks["check"])
    paired = pd.read_csv(tmp_path / "out" / "paired_test.csv")
    np.testing.assert_allclose(
        paired["xgb_minus_control"], paired["xgb_rank"] - paired["fixed_carry_taker"], atol=1e-12
    )
    capsys.readouterr()

    before = sorted(tmp_path.rglob("*"))
    ic = rs.shuffle_check(spec, smoke=True, repeats=2)

    assert sorted(tmp_path.rglob("*")) == before
    assert set(ic) == {"ridge_rank", "xgb_rank"}
    printed = capsys.readouterr().out
    assert printed.count("shuffled-label rank IC") == 2 and "Sharpe" not in printed


def test_preregistration_requires_committed_unmodified_files(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
            cwd=tmp_path, check=True, capture_output=True,
        )

    git("init", "-q")
    exp = tmp_path / "exp"
    exp.mkdir()
    for name in sp.PREREGISTERED:
        (exp / name).write_text("x\n", encoding="utf-8")
    with pytest.raises((RuntimeError, subprocess.CalledProcessError)):
        sp.assert_preregistered(exp, tmp_path)
    git("add", "-A")
    git("commit", "-qm", "prereg")
    sp.assert_preregistered(exp, tmp_path)
    (exp / "panel.py").write_text("changed\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="panel.py"):
        sp.assert_preregistered(exp, tmp_path)


def test_parity_reports_mismatches_only() -> None:
    day = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    frame = pd.DataFrame({"timestamp": day, "symbol": "BTC-USD", **{c: 1.0 for c in check_parity.COLUMNS}})
    other = frame.copy()
    other.loc[1, "close"] = 1.5
    other.loc[2, "funding_1d"] = np.nan

    summary, sides, worst = check_parity.compare(frame, other)

    found = dict(zip(summary["column"], summary["mismatches"]))
    assert found["close"] == 1 and found["funding_1d"] == 1 and found["basis_close"] == 0
    assert sides == {"only_in_4h": 0, "only_in_v1": 0}
    assert set(worst["column"]) == {"close", "funding_1d"}


# --- Fetch ----------------------------------------------------------------------------------

NON_ASCII = "币安人生USDT"


def _zip(text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("data.csv", text)
    return buffer.getvalue()


def _month_csv(dataset: str, month: str) -> str:
    first = pd.Timestamp(f"{month}-01", tz="UTC")
    times = [int((first + i * H4).value // 1_000_000) for i in range(6)]
    if dataset == "fundingRate":
        return "calc_time,funding_interval_hours,last_funding_rate\n" + "".join(
            f"{t + 3},8,0.0001\n" for t in times[::2]
        )
    header = ",".join(fd.KLINE_COLUMNS) + "\n"
    return header + "".join(f"{t},1,1,1,10,5,{t + 1},100,7,1,50,0\n" for t in times)


class FakeArchive:
    """Serves the S3 listing (one key per page) and the zips; `broken` maps a key part to a fault."""

    def __init__(self, months: tuple[str, ...] = ("2025-09", "2025-10", "2025-11")) -> None:
        self.symbols = ["AAAUSDT", "BTCUSDT", "USDCUSDT", "BTCUSDT_250926", "ETHBUSD", NON_ASCII]
        self.files: dict[str, str] = {}
        for symbol in self.symbols:
            for dataset in fd.DATASETS:
                for month in months:
                    key = fd.ArchiveFile(dataset, symbol, month).key
                    self.files[key] = _month_csv(dataset, month)
        self.broken: dict[str, str] = {}
        self.downloads: list[str] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.host.startswith("s3-"):
            return self._list(request.url.params["prefix"], request.url.params.get("marker", ""))
        key = unquote(request.url.path).lstrip("/")
        self.downloads.append(key)
        fault = next((f for part, f in self.broken.items() if part in key), None)
        if fault == "missing":
            return httpx.Response(404)
        if fault == "corrupt":
            return httpx.Response(200, content=_zip(self.files[key])[:-30])
        if fault == "timeout":
            raise httpx.ReadTimeout("slow", request=request)
        if fault == "garbage":
            return httpx.Response(200, content=_zip("open_time,close\nabc,def\n"))
        return httpx.Response(200, content=_zip(self.files[key]))

    def _list(self, prefix: str, marker: str) -> httpx.Response:
        keys, dirs = [], set()
        for key in self.files:
            if key.startswith(prefix):
                head, sep, _ = key[len(prefix):].partition("/")
                (dirs.add(prefix + head + "/") if sep else keys.append(key))
        entries = sorted([(k, "Contents", "Key") for k in keys] + [(d, "CommonPrefixes", "Prefix") for d in dirs])
        rest = [e for e in entries if e[0] > marker]
        body = "".join(f"<{outer}><{inner}>{name}</{inner}></{outer}>" for name, outer, inner in rest[:1])
        if len(rest) > 1:
            body += f"<IsTruncated>true</IsTruncated><NextMarker>{rest[0][0]}</NextMarker>"
        xml = f'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">{body}</ListBucketResult>'
        return httpx.Response(200, content=xml.encode("utf-8"))

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler))


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fd.time, "sleep", lambda s: None)


def _fetch(archive: FakeArchive, out: Path, **kwargs) -> dict:
    with archive.client() as client:
        return fd.run_fetch(out, client=client, **kwargs)


def test_fetch_builds_only_allowed_months_and_symbols(tmp_path: Path) -> None:
    archive = FakeArchive()
    del archive.files[fd.ArchiveFile("fundingRate", "AAAUSDT", "2025-10").key]

    manifest = _fetch(archive, tmp_path)

    assert manifest["full_scope"] is True
    assert manifest["n_symbols_listed"] == 4  # Delivery and BUSD contracts are not USDT perps.
    assert manifest["excluded_in_listing"] == ["USDCUSDT"]
    assert manifest["missing_months"] == {"AAAUSDT": {"fundingRate": ["2025-10"]}}
    assert set(manifest["coins"]) == {"AAAUSDT", "BTCUSDT", NON_ASCII}
    assert not any("2025-11" in k or "USDCUSDT" in k for k in archive.downloads)
    panel = pd.read_parquet(tmp_path / "panel.parquet")
    assert set(panel["raw_symbol"]) == {"AAAUSDT", "BTCUSDT", NON_ASCII}
    assert panel["timestamp"].max() < pd.Timestamp("2025-11-01", tz="UTC")
    assert fd.check_manifest(tmp_path)["rows"] == len(panel)


def test_rerun_uses_the_cache_and_saved_listing(tmp_path: Path) -> None:
    archive = FakeArchive()
    _fetch(archive, tmp_path)
    archive.downloads.clear()
    archive.files[fd.ArchiveFile("klines", "NEWUSDT", "2025-10").key] = _month_csv("klines", "2025-10")

    manifest = _fetch(archive, tmp_path)

    assert archive.downloads == [] and manifest["n_downloaded"] == 0
    assert "NEWUSDT" not in manifest["coins"]


@pytest.mark.parametrize("fault", ["missing", "corrupt", "timeout", "garbage"])
def test_bad_file_stops_the_run_and_leaves_no_panel(tmp_path: Path, fault: str) -> None:
    archive = FakeArchive()
    _fetch(archive, tmp_path)
    bad = fd.ArchiveFile("premiumIndexKlines", "BTCUSDT", "2025-09")
    bad.cache_path(tmp_path).unlink()
    archive.broken[bad.key] = fault

    with pytest.raises(fd.FetchError, match="BTCUSDT"):
        _fetch(archive, tmp_path)

    assert not (tmp_path / "panel.parquet").exists()
    assert not (tmp_path / "manifest.json").exists()
    archive.broken.clear()
    assert _fetch(archive, tmp_path)["full_scope"] is True


def test_partial_or_stale_panel_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    archive = FakeArchive()
    for kwargs in ({"symbols": ["BTCUSDT"]}, {"start": "2025-09"}, {"end": "2025-09"}):
        assert _fetch(archive, tmp_path, **kwargs)["full_scope"] is False
        with pytest.raises(fd.FetchError, match="partial"):
            fd.check_manifest(tmp_path)

    _fetch(archive, tmp_path)
    fd.check_manifest(tmp_path)
    monkeypatch.setattr(fd, "input_hashes", lambda: {"panel.py": "other"})
    with pytest.raises(fd.FetchError, match="changed"):
        fd.check_manifest(tmp_path)
    with pytest.raises(fd.FetchError, match="changed"):
        sp.CryptoCarry4hSpec(tmp_path, require_prereg=False).load_panel(_smoke_config("ridge_rank"))


def test_months_outside_the_window_are_rejected(tmp_path: Path) -> None:
    for kwargs in ({"end": "2025-11"}, {"start": "2020-12"}):
        with pytest.raises(ValueError, match="Months must"):
            fd.run_fetch(tmp_path, **kwargs)
    assert fd.main(["--end", "2026-01", "--out-dir", str(tmp_path)]) == 1


def test_timestamps_from_the_wrong_month_do_not_parse() -> None:
    with pytest.raises(ValueError, match="outside"):
        fd.parse_bars(_month_csv("klines", "2025-09").encode(), "2025-08")


def test_exclusion_list_has_a_reason_for_every_symbol() -> None:
    excluded = fd.load_excluded()
    assert {"USDCUSDT", "ALLUSDT", "BTCDOMUSDT", "DEFIUSDT", "PAXGUSDT"} <= set(excluded)
    assert not {"SPXUSDT", "USTCUSDT", "STBLUSDT"} & set(excluded)  # Coins, not indices or pegs.
