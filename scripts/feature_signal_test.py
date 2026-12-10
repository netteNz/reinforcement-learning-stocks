"""Do the stationary features predict forward returns? Walk-forward, no RL.

Features at close t; entry at close t+1 (the env's next_bar fill); target is the
h-bar return after that entry. Expanding window, quarterly refits, purged so no
training label overlaps the prediction bar.

Null: circularly shift predictions against returns. This preserves the
autocorrelation of both series (overlapping labels, persistent predictions),
which an ordinary t-test on IC would wrongly treat as independent samples.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "audit" / "feature_signal"
TICKERS = ["nvda", "amd", "mu"]
MARKET = ["LogReturn", "VolLogDiff", "RelRange", "RelOpen", "RelMACD", "RSI_Centered", "RelATR",
          "BB_Width", "BB_Upper_Dist", "BB_Lower_Dist", "SMA_Trend", "RelVWAP", "MACD_Signal_Rel", "MACD_Hist_Rel"]
NEWS = ["NewsCount", "SentimentMean", "SentimentStd", "SentimentMin", "SentimentMax", "SentimentConfidenceMean"]
HORIZONS = [1, 5, 20]
START, REFIT, WARMUP, MIN_SHIFT = 1000, 63, 60, 60
COST = 0.0011 + 0.00005  # fee 10bp + slippage 1bp + half of a 1bp spread, per side


class Logit:
    """LogisticRegression on sign(y), exposing a score."""
    def fit(self, X, y):
        self.m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)).fit(X, y > 0)
        return self

    def predict(self, X):
        return self.m.decision_function(X)


MODELS = {
    "ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=100.0)),
    "logit": Logit,
    "gbm": lambda: HistGradientBoostingRegressor(max_depth=3, max_iter=100, learning_rate=0.05,
                                                 min_samples_leaf=50, random_state=0),
}


def load(t):
    d = pd.read_parquet(ROOT / "data" / f"tech_training_data_{t}_stationary.parquet")
    return d.sort_values("Date").reset_index(drop=True)


def target(p, h, delay=1):
    s = pd.Series(p)
    return (s.shift(-delay - h) / s.shift(-delay) - 1).to_numpy()


def walk_forward(frames, make, gap):
    """frames: list of (X, y). Trains on all frames pooled (same dates), predicts each."""
    n = len(frames[0][1])
    preds = [np.full(n, np.nan) for _ in frames]
    for s in range(START, n, REFIT):
        hi = s - gap  # last usable label is realized strictly before bar s
        m = make().fit(np.vstack([X[WARMUP:hi] for X, _ in frames]), np.concatenate([y[WARMUP:hi] for _, y in frames]))
        for p, (X, _) in zip(preds, frames):
            p[s:s + REFIT] = m.predict(X[s:s + REFIT])
    return preds


def ic_test(pred, y):
    ok = np.isfinite(pred) & np.isfinite(y)
    a, b = rankdata(pred[ok]), rankdata(y[ok])
    a, b = (a - a.mean()) / a.std(), (b - b.mean()) / b.std()
    n = len(a)
    # circular cross-correlation: element k is the IC at shift k
    c = np.fft.irfft(np.fft.rfft(a) * np.conj(np.fft.rfft(b)), n) / n
    null = c[MIN_SHIFT:n - MIN_SHIFT]
    return c[0], (1 + (null >= c[0]).sum()) / (1 + len(null)), null.std(), n


def sharpe(r, axis=-1):
    return r.mean(axis) / r.std(axis) * np.sqrt(252)


def strategy(pred, price):
    """Long when pred is above its own trailing-252 median, else cash. Net of cost."""
    med = pd.Series(pred).rolling(252, min_periods=63).median().to_numpy()
    ret = target(price, 1)
    ok = np.isfinite(med) & np.isfinite(ret)
    pos, r = (pred[ok] > med[ok]).astype(float), ret[ok]
    net = pos * r - np.abs(np.diff(pos, prepend=0)) * COST
    k = np.arange(MIN_SHIFT, len(r) - MIN_SHIFT)
    idx = (np.arange(len(r))[None, :] - k[:, None]) % len(r)
    null = sharpe(pos[idx] * r)
    g = sharpe(pos * r)
    return dict(hold=sharpe(r), gross=g, net=sharpe(net), exposure=pos.mean(),
                timing_p=(1 + (null >= g).sum()) / (1 + len(null)))


def bh(p):
    p = np.asarray(p); o = np.argsort(p); n = len(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return q.clip(max=1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    D = {t: load(t) for t in TICKERS}
    assert all((D[t].Date.values == D["nvda"].Date.values).all() for t in TICKERS)
    P = {t: D[t].RawClose.to_numpy() for t in TICKERS}
    for t in TICKERS:
        print(t, "news bars by year:", D[t].assign(y=D[t].Date.dt.year).query("NewsCount>0").groupby("y").size().to_dict())
    X = {t: D[t][MARKET].to_numpy(float) for t in TICKERS}
    XN = {t: D[t][MARKET + NEWS].to_numpy(float) for t in TICKERS}
    year = D["nvda"].Date.dt.year.to_numpy()

    rows, yearly = [], []
    for h in HORIZONS:
        Y = {t: target(P[t], h) for t in TICKERS}
        for mn, mk in MODELS.items():
            runs = {("solo", t): walk_forward([(X[t], Y[t])], mk, h + 1)[0] for t in TICKERS}
            runs |= {("solo+news", t): walk_forward([(XN[t], Y[t])], mk, h + 1)[0] for t in TICKERS}
            runs |= {("pooled", t): p for t, p in zip(TICKERS, walk_forward([(X[t], Y[t]) for t in TICKERS], mk, h + 1))}
            for (kind, t), p in runs.items():
                ic, pv, sd, n = ic_test(p, Y[t])
                rows.append(dict(set=kind, ticker=t, model=mn, h=h, n=n, ic=ic, null_sd=sd, p=pv, **strategy(p, P[t])))
                for yr in np.unique(year[START:]):
                    k = (year == yr) & np.isfinite(p) & np.isfinite(Y[t])
                    if k.sum() > 60:
                        yearly.append(dict(set=kind, ticker=t, model=mn, h=h, year=yr, ic=np.corrcoef(rankdata(p[k]), rankdata(Y[t][k]))[0, 1]))
    R = pd.DataFrame(rows); R["q"] = bh(R.p)
    R.to_csv(OUT / "results.csv", index=False)
    pd.DataFrame(yearly).to_csv(OUT / "yearly_ic.csv", index=False)

    # Positive controls: same pipeline, targets known to be predictable.
    print("\nCONTROL 1: predict |5-bar return| (volatility clusters, should be found)")
    for t in TICKERS:
        y = np.abs(target(P[t], 5)); p = walk_forward([(X[t], y)], MODELS["ridge"], 6)[0]
        print("  %s IC %.3f p %.4f" % (t, *ic_test(p, y)[:2]))
    print("CONTROL 2: add one synthetic feature with a given true IC to h-bar return; power = share with p<.05 (ridge, 20 draws x 3 tickers)")
    rng = np.random.default_rng(0)
    for h in HORIZONS:
        for true in (0.0, 0.05, 0.10):
            res = []
            for t in TICKERS:
                y = target(P[t], h); z = np.nan_to_num((y - np.nanmean(y)) / np.nanstd(y))
                for _ in range(20):
                    f = true * z + np.sqrt(1 - true ** 2) * rng.standard_normal(len(y))
                    p = walk_forward([(np.c_[X[t], f], y)], MODELS["ridge"], h + 1)[0]
                    res.append(ic_test(p, y)[1] < 0.05)
            print("  h=%d true=%.2f power=%.2f" % (h, true, np.mean(res)))

    pd.set_option("display.width", 220, "display.max_rows", 200)
    print("\n", R.round(3).sort_values(["set", "h", "ticker", "model"]).to_string(index=False))
    print("\ntests", len(R), "p<.05:", (R.p < .05).sum(), "q<.10:", (R.q < .1).sum(), "timing_p<.05:", (R.timing_p < .05).sum(), "net>hold:", (R.net > R.hold).sum())

    # Univariate: every feature, full sample, two-sided, BH across all.
    U = []
    for t in TICKERS:
        for h in HORIZONS:
            y = target(P[t], h)
            for j, f in enumerate(MARKET):
                x = X[t][:, j].copy(); x[:WARMUP] = np.nan
                ic, pv, *_ = ic_test(x, y); U.append(dict(ticker=t, h=h, feature=f, ic=ic, p=min(1, 2 * min(pv, 1 - pv + 1e-4))))
    U = pd.DataFrame(U); U["q"] = bh(U.p); U.to_csv(OUT / "univariate.csv", index=False)
    print("\nUnivariate tests", len(U), "p<.05:", (U.p < .05).sum(), "q<.10:", (U.q < .1).sum())
    print(U.sort_values("p").head(10).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
