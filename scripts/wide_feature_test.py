#!/usr/bin/env python3
"""Stage 3: do price-based features predict which stocks beat their sector? (see .claude/plans/stage3-wide-feature-test.md)

18 cells = 2 feature sets x 3 pooled models x 3 horizons. Each cell: real walk-forward IC (mean over
dates of the cross-sectional Spearman), a 200-draw circular-shift null that refits the whole walk-forward,
BH q across the 18, and a long-short sleeve return after costs. A power study plants a feature of known IC.

Usage:
    .venv/Scripts/python scripts/wide_feature_test.py --smoke            # synthetic panel, temp folder
    .venv/Scripts/python scripts/wide_feature_test.py --time-one-draw    # seconds only, no statistics shown
    .venv/Scripts/python scripts/wide_feature_test.py                    # full run (dev data only)
    .venv/Scripts/python scripts/wide_feature_test.py --open-holdout     # only if the saved gate is PASS
"""
from __future__ import annotations

import os

# Single-threaded BLAS/OpenMP in the parent and in every spawned worker (this module is re-imported
# there), before numpy is imported. Parallelism comes from processes, not threads.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Callable, Mapping, Optional  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import lfilter  # noqa: E402
from scipy.stats import norm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from feature_signal_test import COST, MARKET, MODELS  # noqa: E402,F401
from src.feature_panel import Panel, build_panel, forward_target, load_panel  # noqa: E402

OUT = ROOT / "data" / "audit" / "wide_feature"
HORIZONS = [1, 5, 20]
SETS = ["A", "B"]
LEVELS = [0.0, 0.01, 0.02, 0.03]
EXCLUDE = ["NVDA", "AMD", "MU"]
KEYS = ["kind", "set", "model", "h", "level", "draw"]


@dataclass(frozen=True)
class WF:
    start: int = 1000      # first prediction bar
    refit: int = 63
    warmup: int = 60       # first usable training bar (rolling features need history)
    min_shift: int = 252   # null shift at least this far from either end
    min_names: int = 30    # tickers needed on a date for it to count
    min_rows: int = 500    # minimum training rows to fit


CELLS = [(s, m, h) for h in HORIZONS for s in SETS for m in MODELS]  # fixed order -> fixed cell ids


# ----------------------------------------------------------------------------- walk-forward
def walk_forward(X: np.ndarray, Y: np.ndarray, make: Callable, h: int, cfg: WF) -> np.ndarray:
    """Pooled expanding-window predictions, shape (T, N). X (T,N,F), Y (T,N).

    A label at bar q covers closes up to q+1+h, so a refit at bar s trains only on q with q+1+h < s.
    Rows with a NaN/inf feature or label are masked out individually; the (T,N) layout is never
    compacted, so masking cannot shift date alignment.
    """
    T = X.shape[0]
    ok_x = np.isfinite(X).all(axis=2)
    P = np.full(Y.shape, np.nan)
    for s in range(cfg.start, T, cfg.refit):
        hi = s - h - 1
        m = ok_x[cfg.warmup:hi] & np.isfinite(Y[cfg.warmup:hi])
        if m.sum() < cfg.min_rows:
            continue
        ytr = Y[cfg.warmup:hi][m]
        if make is MODELS["logit"] and len(np.unique(ytr > 0)) < 2:  # classifier needs both classes
            continue
        model = make().fit(X[cfg.warmup:hi][m], ytr)
        e = min(s + cfg.refit, T)
        mk = ok_x[s:e]
        blk = np.full((e - s, X.shape[1]), np.nan)
        blk[mk] = model.predict(X[s:e][mk])
        P[s:e] = blk
    return P


def shift_target(Y: np.ndarray, k: int) -> np.ndarray:
    """Circular shift along dates, identical for every ticker (keeps same-day correlation and stock drift)."""
    return np.roll(Y, k, axis=0)


# ----------------------------------------------------------------------------- statistics
def date_ics(P: np.ndarray, Y: np.ndarray, min_names: int) -> np.ndarray:
    """Spearman IC across tickers per date; NaN where fewer than min_names tickers have both values."""
    ok = np.isfinite(P) & np.isfinite(Y)
    a = pd.DataFrame(np.where(ok, P, np.nan)).rank(axis=1).to_numpy()
    b = pd.DataFrame(np.where(ok, Y, np.nan)).rank(axis=1).to_numpy()
    n = ok.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        a = a - np.nansum(a, axis=1, keepdims=True) / np.maximum(n, 1)[:, None]
        b = b - np.nansum(b, axis=1, keepdims=True) / np.maximum(n, 1)[:, None]
        num = np.nansum(a * b, axis=1)
        den = np.sqrt(np.nansum(a * a, axis=1) * np.nansum(b * b, axis=1))
        ic = num / den
    ic[(n < min_names) | ~np.isfinite(ic)] = np.nan
    return ic


def _fmean(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else np.nan


def net_daily(P: np.ndarray, Y: np.ndarray, h: int, cost: float, min_names: int, frac: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Long top fifth / short bottom fifth by prediction, sector-relative returns, h overlapping sleeves.

    Book = 0.5 long + 0.5 short (gross 1). The sleeve opened at bar t earns 0.5*(L-S) over h bars and is
    1/h of the book, so its contribution is 0.5*(L-S)/h, attributed to its entry bar. Each day one sleeve
    opens (1/h of the book traded) and one closes (1/h), so turnover is 2/h of the book per day and
    cost is `cost` * 2/h. Names are ranked on predictions only; names whose label is NaN just drop
    out of the leg averages. Returns (gross, net) per bar, NaN where the date does not qualify.
    """
    T = P.shape[0]
    gross = np.full(T, np.nan)
    for t in range(T):
        v = np.flatnonzero(np.isfinite(P[t]))
        if len(v) < min_names:
            continue
        k = max(1, int(len(v) * frac))
        o = v[np.argsort(P[t, v], kind="stable")]
        lo, hi = _fmean(Y[t, o[:k]]), _fmean(Y[t, o[-k:]])
        if np.isfinite(lo) and np.isfinite(hi):
            gross[t] = 0.5 * (hi - lo) / h
    return gross, gross - cost * 2.0 / h


def yearly_pos_share(ics: np.ndarray, years: np.ndarray, min_dates: int = 60) -> float:
    d = pd.DataFrame({"ic": ics, "y": years}).dropna()
    g = d.groupby("y")["ic"].agg(["mean", "size"])
    g = g[g["size"] >= min_dates]
    return float((g["mean"] > 0).mean()) if len(g) else 0.0


def evaluate(P: np.ndarray, Y: np.ndarray, h: int, years: np.ndarray, cfg: WF, rows: Optional[slice] = None) -> dict:
    sl = rows or slice(None)
    ics = date_ics(P[sl], Y[sl], cfg.min_names)
    gross, net = net_daily(P[sl], Y[sl], h, COST, cfg.min_names)
    return dict(ic=_fmean(ics),
                gross=_fmean(gross), net=_fmean(net),
                pos_share=yearly_pos_share(ics, years[sl]), n_dates=int(np.isfinite(ics).sum()))


def p_value(real: float, null: np.ndarray) -> float:
    null = np.asarray(null, float)
    return (1 + int((null >= real).sum())) / (1 + len(null))


def bh(p) -> np.ndarray:
    p = np.asarray(p, float); o = np.argsort(p); n = len(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return q.clip(max=1)


# ----------------------------------------------------------------------------- one task
def null_offset(cell_id: int, draw: int, T: int, cfg: WF) -> int:
    rng = np.random.default_rng([cell_id + 1, draw + 1])
    return int(rng.integers(cfg.min_shift, T - cfg.min_shift + 1))


def cell_stat(X: np.ndarray, Y: np.ndarray, make: Callable, h: int, cfg: WF, years: np.ndarray,
              cell_id: int, draw: int) -> dict:
    """draw == -1 is the real run; draw >= 0 refits the whole walk-forward on a time-shifted target."""
    if draw >= 0:
        Y = shift_target(Y, null_offset(cell_id, draw, len(Y), cfg))
    return evaluate(walk_forward(X, Y, make, h, cfg), Y, h, years, cfg)


def plant_feature(Y: np.ndarray, ic: float, h: int, rng: np.random.Generator) -> np.ndarray:
    """Feature with per-date cross-sectional IC `ic` against the rank-normalized target. The noise part is AR(1)
    over time with phi = 1 - 1/h, so the feature is as slow-moving as the horizon."""
    r = pd.DataFrame(Y).rank(axis=1).to_numpy()
    n = np.isfinite(Y).sum(axis=1, keepdims=True)
    z = np.nan_to_num(norm.ppf((r - 0.5) / np.maximum(n, 1)))
    phi = 1.0 - 1.0 / h
    w = rng.standard_normal(Y.shape)
    noise = lfilter([np.sqrt(1 - phi * phi)], [1.0, -phi], w, axis=0)
    return ic * z + np.sqrt(1 - ic * ic) * noise


class Worker:
    """Per-process state: panel loaded once, targets cached per horizon."""
    panel: Panel
    cfg: WF
    years: np.ndarray
    Y: dict[int, np.ndarray]

    def __init__(self, panel: Panel, cfg: WF):
        self.panel, self.cfg = panel, cfg
        self.years = pd.DatetimeIndex(panel.dates).year.to_numpy()
        self.Y: dict[int, np.ndarray] = {}

    def target(self, h: int) -> np.ndarray:
        if h not in self.Y:
            self.Y[h] = forward_target(self.panel.close, self.panel.etf_close, h)
        return self.Y[h]

    def run(self, task: dict) -> dict:
        h, X = task["h"], (self.panel.xa if task["set"] == "A" else self.panel.xb)
        Y = self.target(h)
        if task["kind"] == "cell":
            cid = CELLS.index((task["set"], task["model"], h))
            stat = cell_stat(X, Y, MODELS[task["model"]], h, self.cfg, self.years, cid, task["draw"])
        else:  # power
            rng = np.random.default_rng([7, HORIZONS.index(h), LEVELS.index(task["level"]), task["draw"]])
            f = plant_feature(Y, task["level"], h, rng)
            stat = evaluate(walk_forward(np.concatenate([X, f[:, :, None]], axis=2), Y, MODELS["ridge"], h, self.cfg),
                            Y, h, self.years, self.cfg)
        return {**task, **stat}


_W: Optional[Worker] = None


def synthetic_frames(n_stocks: int = 44, n_bars: int = 1300, seed: int = 0) -> tuple[dict, dict]:
    """Random-walk OHLCV with a market, 11 sector and idiosyncratic factor; no cross-sectional alpha."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-02", periods=n_bars)
    mkt = rng.normal(3e-4, 0.01, n_bars)
    secs = {f"E{i}": rng.normal(0, 0.006, n_bars) for i in range(11)}

    def ohlcv(ret: np.ndarray) -> pd.DataFrame:
        c = 100 * np.exp(np.cumsum(ret))
        o = np.r_[c[0], c[:-1]] * np.exp(rng.normal(0, 0.003, n_bars))
        hi = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.004, n_bars)))
        lo = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.004, n_bars)))
        v = rng.lognormal(15, 0.3, n_bars)
        return pd.DataFrame(dict(Date=dates, Open=o, High=hi, Low=lo, Close=c, Volume=v))

    vix = 15 * np.exp(0.3 * np.sin(np.arange(n_bars) / 50) + rng.normal(0, 0.03, n_bars))
    raw = {"SPY": ohlcv(mkt), "^VIX": pd.DataFrame(dict(Date=dates, Open=vix, High=vix, Low=vix, Close=vix, Volume=0.0))}
    universe: dict[str, list[str]] = {}
    for i, (etf, s) in enumerate(secs.items()):
        raw[etf] = ohlcv(mkt + s)
        universe[etf] = []
        for j in range(n_stocks // 11):
            name = f"S{i}_{j}"
            raw[name] = ohlcv(mkt + s + rng.normal(0, 0.012, n_bars)); universe[etf].append(name)
    return raw, universe


def init_worker(source: dict) -> None:
    global _W
    cfg = WF(**source["cfg"])
    if source["kind"] == "synthetic":
        raw, universe = synthetic_frames(**source["args"])
        panel = build_panel(raw, universe)
    else:
        panel = load_panel()
    _W = Worker(panel, cfg)


def run_task(task: dict) -> dict:
    assert _W is not None
    return _W.run(task)


# ----------------------------------------------------------------------------- driver
def all_tasks(draws: int, power_draws: int) -> list[dict]:
    t = [dict(kind="cell", set=s, model=m, h=h, level=np.nan, draw=d) for (s, m, h) in CELLS for d in range(-1, draws)]
    t += [dict(kind="power", set="A", model="ridge", h=h, level=lv, draw=d) for h in HORIZONS for lv in LEVELS for d in range(power_draws)]
    return t


def _key(r: Mapping) -> tuple:
    lv = r["level"]
    return (r["kind"], r["set"], r["model"], int(r["h"]), -1.0 if pd.isna(lv) else round(float(lv), 4), int(r["draw"]))


def run_all(source: dict, out: Path, draws: int, power_draws: int, workers: int,
            tasks: Optional[list[dict]] = None) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    ck = out / "draws.csv"
    done = set()
    if ck.exists():
        done = {_key(r) for r in pd.read_csv(ck).to_dict("records")}
    todo = [t for t in (tasks or all_tasks(draws, power_draws)) if _key(t) not in done]
    print(f"{len(todo)} tasks to run ({len(done)} already in {ck.name}), workers={workers}", flush=True)
    new = not ck.exists()
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(source,)) as ex, open(ck, "a", encoding="utf-8") as f:
        futs = [ex.submit(run_task, t) for t in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            row = pd.DataFrame([fu.result()])
            row.to_csv(f, header=new, index=False); f.flush(); new = False
            if i % 100 == 0:
                print(f"  {i}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
    return pd.read_csv(ck)


def summarize(res: pd.DataFrame, min_ic: float = 0.02) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rows = []
    for (s, m, h) in CELLS:
        c = res[(res.kind == "cell") & (res.set == s) & (res.model == m) & (res.h == h)]
        real, null = c[c.draw == -1], c[c.draw >= 0]
        r = real.iloc[0]
        rows.append(dict(set=s, model=m, h=h, ic=r.ic, p=p_value(r.ic, null.ic.to_numpy()), n_null=len(null),
                         pos_year_share=r.pos_share, gross_daily=r.gross, net_daily=r.net, null_sd=null.ic.std(), n_dates=r.n_dates))
    cells = pd.DataFrame(rows)
    cells["q"] = bh(cells.p)
    cells["pass"] = (cells.ic >= min_ic) & (cells.q < 0.10) & (cells.pos_year_share >= 2 / 3) & (cells.net_daily > 0)
    pw = []
    for h in HORIZONS:
        nul = res[(res.kind == "cell") & (res.set == "A") & (res.model == "ridge") & (res.h == h) & (res.draw >= 0)].ic
        thr = float(np.quantile(nul, 0.95))
        for lv in LEVELS:
            d = res[(res.kind == "power") & (res.h == h) & (np.isclose(res.level, lv))]
            pw.append(dict(h=h, level=lv, threshold=thr, power=float((d.ic > thr).mean()) if len(d) else np.nan, n=len(d)))
    power = pd.DataFrame(pw)
    p02 = power[np.isclose(power.level, 0.02)].power
    if cells["pass"].any():
        label = "PASS"
    elif (cells.q < 0.10).any():
        label = "SMALL"
    elif (p02 >= 0.80).all():
        label = "FAIL"
    else:
        label = "INCONCLUSIVE"
    best = cells[cells["pass"]].sort_values(["q", "ic"], ascending=[True, False]).head(1)
    gate = dict(result=label, best_cell=None if best.empty else best.iloc[0][["set", "model", "h"]].to_dict())
    return cells, power, gate


def report(res: pd.DataFrame, out: Path) -> dict:
    cells, power, gate = summarize(res)
    cells.to_csv(out / "cells.csv", index=False); power.to_csv(out / "power.csv", index=False)
    (out / "gate.json").write_text(json.dumps(gate, indent=1, default=str), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(cells.round(4).to_string(index=False))
    print(power.round(3).to_string(index=False))
    print("GATE:", gate["result"], gate["best_cell"])
    return gate


# ----------------------------------------------------------------------------- holdout
def open_holdout(out: Path, cfg: WF) -> None:
    gate_path = out / "gate.json"
    gate = json.loads(gate_path.read_text()) if gate_path.exists() else {"result": "none"}
    if gate["result"] != "PASS":
        raise SystemExit(f"refusing: saved gate result is {gate['result']}, not PASS")
    marker = out / "holdout_opened.json"
    if marker.exists():
        raise SystemExit("holdout already opened once: " + marker.read_text())
    panel = load_panel(open_holdout=True)
    s, m, h = (gate["best_cell"][k] for k in ("set", "model", "h"))
    X = panel.xa if s == "A" else panel.xb
    Y = forward_target(panel.close, panel.etf_close, h)
    P = walk_forward(X, Y, MODELS[m], h, cfg)
    years = pd.DatetimeIndex(panel.dates).year.to_numpy()
    sl = slice(panel.n_dev, None)
    keep = np.array([t not in EXCLUDE for t in panel.tickers])
    res = {"cell": [s, m, h],
           "all_tickers": evaluate(P, Y, h, years, cfg, sl),
           "excluding_nvda_amd_mu": evaluate(P[:, keep], Y[:, keep], h, years, cfg, sl)}
    d = res["excluding_nvda_amd_mu"]
    res["confirmed"] = bool(d["ic"] >= 0.02 and d["net"] > 0)
    marker.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


# ----------------------------------------------------------------------------- CLI
def time_one_draw(source: dict, draws: int, power_draws: int, workers: int) -> None:
    """Times one null (shifted-target) draw per set x model x horizon. Prints seconds only."""
    init_worker(source)
    secs: dict[tuple, float] = {}
    for (s, m, h) in CELLS:
        t0 = time.time()
        run_task(dict(kind="cell", set=s, model=m, h=h, level=np.nan, draw=0))
        secs[(s, m, h)] = time.time() - t0
        print(f"null draw  set={s} model={m:5s} h={h:2d}  {secs[(s, m, h)]:6.1f}s", flush=True)
    total = sum(secs.values()) * (draws + 1)
    total += sum(secs[("A", "ridge", h)] for h in HORIZONS) * len(LEVELS) * power_draws
    print(f"estimated serial total {total / 3600:.2f} h; with {workers} workers (ideal scaling) {total / workers / 3600:.2f} h")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--time-one-draw", action="store_true")
    ap.add_argument("--open-holdout", action="store_true")
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--power-draws", type=int, default=40)
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()

    if args.smoke:
        cfg = WF(start=700, min_shift=252)
        source = dict(kind="synthetic", args=dict(n_stocks=44, n_bars=1300, seed=1), cfg=cfg.__dict__)
        out = Path(tempfile.mkdtemp(prefix="wide_feature_smoke_"))
        print("smoke output folder:", out)
        res = run_all(source, out, draws=3, power_draws=2, workers=2)
        report(res, out)
        return
    cfg = WF()
    source = dict(kind="real", cfg=cfg.__dict__)
    if args.time_one_draw:
        time_one_draw(source, args.draws, args.power_draws, args.workers)
    elif args.open_holdout:
        open_holdout(OUT, cfg)
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        res = run_all(source, OUT, args.draws, args.power_draws, args.workers)
        report(res, OUT)


if __name__ == "__main__":
    main()
