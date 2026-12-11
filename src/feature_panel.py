"""Date x ticker panel for the wide feature test (stage 3).

Everything here is causal: a feature at bar t uses data up to and including close t. The target for
horizon h at bar t is the return from close t+1 to close t+1+h (the env's next-bar fill), minus the
sector ETF's return over the same bars. The holdout (final 18 calendar months) is cut from the RAW
frames before any feature or target is computed, so a hidden holdout cannot leak through a rolling
window or a forward label.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from src.feature_engineering import compute_stationary_features
from src.market_data import build_training_frame, parse_and_normalize_ohlcv

ROOT = Path(__file__).resolve().parents[1]
UNIVERSE_DIR = ROOT / "data" / "universe"
UNIVERSE_JSON = ROOT / "config" / "feature_universe.json"
HOLDOUT_MONTHS = 18
MARKET = ["LogReturn", "VolLogDiff", "RelRange", "RelOpen", "RelMACD", "RSI_Centered", "RelATR",
          "BB_Width", "BB_Upper_Dist", "BB_Lower_Dist", "SMA_Trend", "RelVWAP", "MACD_Signal_Rel", "MACD_Hist_Rel"]
EXTRA = (["rel_sector_%d" % k for k in (5, 20, 60, 120)] + ["sector_vs_spy_%d" % k for k in (20, 60)]
         + ["spy_ret_%d" % k for k in (20, 60)] + ["vix_level", "vix_chg5", "vix_z252"])
SPY, VIX = "SPY", "^VIX"
OHLCV = ["Open", "High", "Low", "Close", "Volume"]


@dataclass(frozen=True)
class Panel:
    dates: np.ndarray        # (T,) datetime64[ns]
    tickers: list[str]
    etfs: list[str]          # sector ETF per ticker
    close: np.ndarray        # (T, N)
    etf_close: np.ndarray    # (T, N) sector ETF close mapped to each ticker
    xa: np.ndarray           # (T, N, 14)   set A
    xb: np.ndarray           # (T, N, 14+11) set B
    n_dev: int               # bars before the holdout; == T unless the holdout is open

    @property
    def n_bars(self) -> int:
        return len(self.dates)


def load_universe(path: Path = UNIVERSE_JSON) -> dict[str, list[str]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def all_symbols(universe: Mapping[str, Sequence[str]]) -> list[str]:
    return [SPY, VIX, *universe.keys(), *(t for ts in universe.values() for t in ts)]


def stationary_features(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """The repo's own 14 features for one symbol, indexed by Date. ohlcv: Date + Open..Volume."""
    f = ohlcv[["Date", *OHLCV]].copy()
    f["Ticker"] = "X"
    frame = build_training_frame(parse_and_normalize_ohlcv(f))
    return compute_stationary_features(frame).set_index("Date")[MARKET]


def _lag_ret(close: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(close, np.nan)
    out[k:] = close[k:] / close[:-k] - 1.0
    return out


def forward_target(close: np.ndarray, etf_close: np.ndarray, h: int) -> np.ndarray:
    """y[t] = ret(close[t+1] -> close[t+1+h]) minus the same for the sector ETF; NaN where it needs bars past the end."""
    def fwd(c: np.ndarray) -> np.ndarray:
        out = np.full_like(c, np.nan)
        out[: len(c) - 1 - h] = c[1 + h:] / c[1: len(c) - h] - 1.0
        return out
    return fwd(close) - fwd(etf_close)


def _vix_features(vix: np.ndarray) -> np.ndarray:
    s = pd.Series(vix)
    z = (s - s.rolling(252).mean()) / s.rolling(252).std()
    chg = np.log(s / s.shift(5))
    return np.c_[vix, chg.to_numpy(), z.to_numpy()]


def build_panel(raw: Mapping[str, pd.DataFrame], universe: Mapping[str, Sequence[str]],
                end: pd.Timestamp | None = None) -> Panel:
    """raw: symbol -> frame (Date, Open..Volume). Symbols missing from raw (dropped) are skipped.

    Aligns on SPY's calendar without filling prices: a missing bar stays NaN and is masked downstream.
    """
    if SPY not in raw or VIX not in raw:
        raise ValueError("SPY and ^VIX are required")
    cut = {k: v[v["Date"] <= end] if end is not None else v for k, v in raw.items()}
    dates = pd.DatetimeIndex(cut[SPY]["Date"].sort_values().unique())
    px = lambda sym: cut[sym].set_index("Date")["Close"].reindex(dates).to_numpy(float)  # noqa: E731
    spy = px(SPY)
    vix = pd.Series(px(VIX)).ffill(limit=3).to_numpy()
    tickers, etfs = [], []
    for etf, names in universe.items():
        if etf in cut:
            for t in names:
                if t in cut:
                    tickers.append(t); etfs.append(etf)
    if not tickers:
        raise ValueError("no usable tickers")
    close = np.column_stack([px(t) for t in tickers])
    etf_close = np.column_stack([px(e) for e in etfs])
    spy_ret = {k: _lag_ret(spy, k) for k in (20, 60)}
    vixf = _vix_features(vix)
    T, N = close.shape
    xa = np.full((T, N, len(MARKET)), np.nan)
    xb = np.full((T, N, len(MARKET) + len(EXTRA)), np.nan)
    for j, t in enumerate(tickers):
        xa[:, j, :] = stationary_features(cut[t]).reindex(dates).to_numpy(float)
    xb[:, :, : len(MARKET)] = xa
    c = len(MARKET)
    for k in (5, 20, 60, 120):
        xb[:, :, c] = _lag_ret(close, k) - _lag_ret(etf_close, k); c += 1
    for k in (20, 60):
        xb[:, :, c] = _lag_ret(etf_close, k) - spy_ret[k][:, None]; c += 1
    for k in (20, 60):
        xb[:, :, c] = spy_ret[k][:, None]; c += 1
    for i in range(3):
        xb[:, :, c] = vixf[:, i][:, None]; c += 1
    return Panel(dates.to_numpy(), tickers, etfs, close, etf_close, xa, xb, T)


def holdout_cutoff(last_date: pd.Timestamp) -> pd.Timestamp:
    """Dev bars are dates <= this; holdout bars are later."""
    return last_date - pd.DateOffset(months=HOLDOUT_MONTHS)


def read_symbol(directory: Path, sym: str) -> pd.DataFrame:
    return pd.read_parquet(directory / (sym.replace("^", "_") + ".parquet"))


def load_panel(directory: Path = UNIVERSE_DIR, universe_path: Path = UNIVERSE_JSON,
               open_holdout: bool = False) -> Panel:
    """Dev panel only unless open_holdout. The cutoff is frozen in _meta.json at download time so a
    later re-download cannot silently move the holdout."""
    meta = json.loads((directory / "_meta.json").read_text(encoding="utf-8"))
    cutoff = pd.Timestamp(meta["dev_cutoff"])
    raw = {s: read_symbol(directory, s) for s in meta["kept"]}
    panel = build_panel(raw, load_universe(universe_path), end=None if open_holdout else cutoff)
    n_dev = int((pd.DatetimeIndex(panel.dates) <= cutoff).sum())
    return Panel(panel.dates, panel.tickers, panel.etfs, panel.close, panel.etf_close, panel.xa, panel.xb, n_dev)
