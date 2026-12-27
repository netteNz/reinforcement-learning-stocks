"""Stage-3 wide feature test: causality, purging, holdout, null, costs. Synthetic data only."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "scripts"))

import wide_feature_test as w  # noqa: E402
from src.feature_panel import build_panel, forward_target, load_panel  # noqa: E402

CFG = w.WF(start=150, refit=50, warmup=40, min_shift=60, min_names=30, min_rows=300)


@pytest.fixture(scope="module")
def synth():
    raw, universe = w.synthetic_frames(n_stocks=44, n_bars=500, seed=3)
    return raw, universe, build_panel(raw, universe)


def _perturb_after(raw, t0, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for k, df in raw.items():
        d = df.copy()
        f = np.exp(rng.normal(0.0, 0.2, (len(d) - t0 - 1, 4)))
        d.loc[d.index[t0 + 1:], ["Open", "High", "Low", "Close"]] = d[["Open", "High", "Low", "Close"]].to_numpy()[t0 + 1:] * f
        if k != "^VIX":
            d.loc[d.index[t0 + 1:], "Volume"] = d["Volume"].to_numpy()[t0 + 1:] * rng.uniform(0.2, 5, len(f))
        out[k] = d
    return out


def test_features_up_to_t_unchanged_by_later_prices(synth):
    raw, universe, base = synth
    t0 = 300
    alt = build_panel(_perturb_after(raw, t0), universe)
    for name in ("xa", "xb"):
        a, b = getattr(base, name), getattr(alt, name)
        np.testing.assert_array_equal(a[: t0 + 1], b[: t0 + 1])
        assert not np.array_equal(np.nan_to_num(a[t0 + 1:]), np.nan_to_num(b[t0 + 1:]))  # perturbation did matter


@pytest.mark.parametrize("model,h", [("ridge", 5), ("gbm", 1)])
def test_predictions_up_to_t_unchanged_where_no_label_reaches_past_t(synth, model, h):
    raw, universe, base = synth
    t0 = 300
    alt = build_panel(_perturb_after(raw, t0), universe)
    P = []
    for p in (base, alt):
        Y = forward_target(p.close, p.etf_close, h)
        P.append(w.walk_forward(p.xb, Y, w.MODELS[model], h, CFG))
    # Refit at s uses labels closing at <= s-1; so every block with s <= t0+1 is untouched for bars <= t0.
    np.testing.assert_array_equal(P[0][: t0 + 1], P[1][: t0 + 1])
    assert not np.array_equal(np.nan_to_num(P[0][t0 + 1:]), np.nan_to_num(P[1][t0 + 1:]))


def test_target_is_exactly_t1_to_t1h_minus_sector():
    c = np.array([[10.0], [11.0], [12.0], [15.0], [14.0], [20.0], [21.0]])
    e = np.array([[100.0], [100.0], [110.0], [120.0], [121.0], [130.0], [132.0]])
    h = 2
    y = forward_target(c, e, h)
    for t in range(len(c) - 1 - h):
        want = (c[t + 1 + h, 0] / c[t + 1, 0] - 1) - (e[t + 1 + h, 0] / e[t + 1, 0] - 1)
        assert y[t, 0] == pytest.approx(want)
    assert np.isnan(y[-(h + 1):]).all() and np.isfinite(y[: -(h + 1)]).all()
    assert y[0, 0] == pytest.approx((15 / 11 - 1) - (120 / 100 - 1))


def _write_universe(tmp_path, raw, universe, cutoff):
    d = tmp_path / "u"
    d.mkdir()
    for s, df in raw.items():
        df.to_parquet(d / (s.replace("^", "_") + ".parquet"), index=False)
    (d / "_meta.json").write_text(json.dumps({"kept": list(raw), "dev_cutoff": str(cutoff.date())}))
    (tmp_path / "uni.json").write_text(json.dumps(universe))
    return d, tmp_path / "uni.json"


def test_holdout_hidden_by_default_and_no_dev_label_reaches_it(tmp_path, synth):
    raw, universe, _ = synth
    cutoff = raw["SPY"]["Date"].iloc[399]
    d, uj = _write_universe(tmp_path, raw, universe, cutoff)
    dev = load_panel(d, uj)
    full = load_panel(d, uj, open_holdout=True)
    assert pd.Timestamp(dev.dates.max()) <= cutoff and dev.n_dev == dev.n_bars == 400
    assert full.n_bars == 500 and full.n_dev == 400
    np.testing.assert_array_equal(dev.xb, full.xb[:400])  # features identical: causal, cut applied to raw data
    for h in (1, 5, 20):
        y = forward_target(dev.close, dev.etf_close, h)
        last_labelled = np.flatnonzero(np.isfinite(y).any(axis=1)).max()
        assert last_labelled + 1 + h <= dev.n_bars - 1          # label's last close is a dev bar
        assert np.isnan(y[-(h + 1):]).all()                     # last h+1 bars dropped
        yf = forward_target(full.close, full.etf_close, h)
        np.testing.assert_allclose(y[: 400 - 1 - h], yf[: 400 - 1 - h])


def test_null_shift_identical_for_all_tickers_and_refits(synth):
    _, _, p = synth
    h = 5
    Y = forward_target(p.close, p.etf_close, h)
    k = w.null_offset(3, 0, len(Y), CFG)
    S = w.shift_target(Y, k)
    for j in range(Y.shape[1]):
        np.testing.assert_array_equal(S[:, j], np.roll(Y[:, j], k))
    assert CFG.min_shift <= k <= len(Y) - CFG.min_shift

    fits = []

    class Spy:
        def __init__(self):
            self.m = w.MODELS["ridge"]()

        def fit(self, X, y):
            fits.append(len(y)); self.m.fit(X, y); return self

        def predict(self, X):
            return self.m.predict(X)

    years = pd.DatetimeIndex(p.dates).year.to_numpy()
    real = w.cell_stat(p.xa, Y, Spy, h, CFG, years, 3, -1)
    n_real = len(fits); fits.clear()
    null = w.cell_stat(p.xa, Y, Spy, h, CFG, years, 3, 0)
    assert len(fits) == n_real > 1                              # whole walk-forward refitted, same schedule
    manual = w.evaluate(w.walk_forward(p.xa, S, w.MODELS["ridge"], h, CFG), S, h, years, CFG)
    assert null["ic"] == pytest.approx(manual["ic"]) and null["ic"] != pytest.approx(real["ic"])


@pytest.mark.parametrize("h", [1, 5, 20])
def test_training_is_purged(h):
    T, N = 400, 36
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.standard_normal((T, N, 2)), np.broadcast_to(np.arange(T, dtype=float)[:, None, None], (T, N, 1))], axis=2)
    Y = rng.standard_normal((T, N))
    seen = []

    class Rec:
        def fit(self, Xt, y):
            self.mx = Xt[:, -1].max(); return self

        def predict(self, Xp):
            seen.append((self.mx, Xp[:, -1].min())); return np.zeros(len(Xp))

    w.walk_forward(X, Y, Rec, h, CFG)
    assert seen
    for last_train_bar, first_pred_bar in seen:
        assert last_train_bar + 1 + h < first_pred_bar          # training label closes strictly before the prediction bar


def test_nan_rows_masked_without_shifting_dates():
    T, N = 300, 36
    rng = np.random.default_rng(1)
    X = rng.standard_normal((T, N, 3)); Y = rng.standard_normal((T, N))
    X[:, 5, 0] = np.nan; Y[200:210, 7] = np.nan
    P = w.walk_forward(X, Y, w.MODELS["logit"], 1, CFG)
    assert np.isnan(P[:, 5]).all() and np.isfinite(P[CFG.start:, 6]).all() and P.shape == Y.shape
    assert np.isnan(P[: CFG.start]).all()


def test_date_ics_matches_scipy():
    rng = np.random.default_rng(2)
    P, Y = rng.standard_normal((5, 40)), rng.standard_normal((5, 40))
    P[1, :3] = np.nan; Y[2, 5] = np.nan
    got = w.date_ics(P, Y, 30)
    for t in range(5):
        ok = np.isfinite(P[t]) & np.isfinite(Y[t])
        assert got[t] == pytest.approx(spearmanr(P[t, ok], Y[t, ok])[0])
    assert np.isnan(w.date_ics(P, Y, 40)[1])


# ----- end to end -------------------------------------------------------------------------------
E2E = w.WF(start=250, refit=63, warmup=20, min_shift=100, min_names=30, min_rows=300)
YEARS = pd.bdate_range("2015-01-02", periods=700).year.to_numpy()


def _p(X, Y, draws=40, h=1, model="ridge"):
    real = w.cell_stat(X, Y, w.MODELS[model], h, E2E, YEARS, 0, -1)["ic"]
    null = [w.cell_stat(X, Y, w.MODELS[model], h, E2E, YEARS, 0, d)["ic"] for d in range(draws)]
    return real, w.p_value(real, np.array(null))


def test_strong_planted_signal_gives_low_p():
    rng = np.random.default_rng(10)
    s = rng.standard_normal((700, 40, 1))
    Y = 0.05 * s[:, :, 0] + rng.standard_normal((700, 40))
    real, p = _p(np.concatenate([s, rng.standard_normal((700, 40, 2))], axis=2), Y)
    assert real > 0.03 and p < 0.05


def test_pure_noise_is_not_significant():
    rng = np.random.default_rng(11)
    real, p = _p(rng.standard_normal((700, 40, 3)), rng.standard_normal((700, 40)))
    assert p > 0.02


def test_permanent_outperformer_with_no_timing_is_not_significant():
    rng = np.random.default_rng(12)
    drift = rng.normal(0, 0.5, 40)                                    # some stocks always win
    Y = drift[None, :] + rng.standard_normal((700, 40))
    X = (drift[None, :] + rng.normal(0, 0.05, (700, 40)))[:, :, None]  # feature identifies them
    real, p = _p(X, Y)
    assert real > 0.2          # the model does find the winners ...
    assert p > 0.02            # ... but the shift null keeps stock drift, so it is not called a signal


# ----- costs ------------------------------------------------------------------------------------
def test_sleeve_cost_hand_computed():
    # 5 names, top/bottom fifth = 1 name each side, h=2, cost 0.001 per unit turnover.
    P = np.array([[5.0, 4, 3, 2, 1]])
    Y = np.array([[0.04, 0.0, 0.0, 0.0, -0.02]])
    g, n = w.net_daily(P, Y, h=2, cost=0.001, min_names=5)
    assert g[0] == pytest.approx(0.5 * (0.04 + 0.02) / 2)          # 0.015: half-book per leg, 1/h sleeve
    assert (g - n)[0] == pytest.approx(0.001 * 2 / 2)              # 2/h of the book traded per day
    assert n[0] == pytest.approx(0.014)


def test_sleeve_cost_matches_explicit_book_turnover():
    h, N, k, T = 3, 12, 2, 30
    rng = np.random.default_rng(5)
    sleeves = np.zeros((T, N))
    for t in range(T):                                              # each sleeve: disjoint long/short names
        perm = rng.permutation(N)
        sleeves[t, perm[:k]] = 0.5 / k; sleeves[t, perm[-k:]] = -0.5 / k
    book = np.array([sleeves[max(0, t - h + 1): t + 1].sum(0) / h for t in range(T)])
    turnover = np.abs(np.diff(book, axis=0))[h:].sum(1)            # steady state
    # Overlap between a sleeve and its sibling can only net trades, so the formula is an upper bound.
    assert (turnover <= 2 / h + 1e-12).all() and turnover.max() == pytest.approx(2 / h)


def test_costs_lower_returns():
    rng = np.random.default_rng(6)
    P, Y = rng.standard_normal((50, 40)), rng.standard_normal((50, 40)) * 0.01
    g, n = w.net_daily(P, Y, 5, w.COST, 30)
    assert (n < g).all() and np.allclose(g - n, 2 * w.COST / 5)
    g0, n0 = w.net_daily(P, Y, 5, 0.0, 30)
    np.testing.assert_allclose(g0, n0)


def test_identical_results_for_1_and_2_workers(tmp_path):
    cfg = w.WF(start=300, refit=63, warmup=60, min_shift=100, min_names=30, min_rows=300)
    source = dict(kind="synthetic", args=dict(n_stocks=44, n_bars=600, seed=4), cfg=cfg.__dict__)
    tasks = [dict(kind="cell", set=s, model=m, h=h, level=np.nan, draw=d)
             for (s, m, h) in [("A", "ridge", 1), ("B", "logit", 5)] for d in (-1, 0, 1)]
    tasks.append(dict(kind="power", set="A", model="ridge", h=5, level=0.03, draw=0))
    a = w.run_all(source, tmp_path / "w1", 0, 0, 1, tasks)
    b = w.run_all(source, tmp_path / "w2", 0, 0, 2, tasks)
    cols = ["kind", "set", "model", "h", "draw"]
    a, b = (x.sort_values(cols).reset_index(drop=True) for x in (a, b))
    pd.testing.assert_frame_equal(a, b)
    again = w.run_all(source, tmp_path / "w1", 0, 0, 1, tasks)     # resume: nothing re-run, nothing duplicated
    assert len(again) == len(a)
