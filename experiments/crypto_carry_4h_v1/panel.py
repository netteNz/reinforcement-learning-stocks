"""4h bars -> one row per coin per UTC day, with features, labels and realized returns.

Row D (timestamp D 00:00) has features from bars with open_time in [D, D+1) and settlements in
[D 00:00, D 23:59] only. It trades at D+1 16:00 (T1) and exits at D+2 16:00 (T2). The price at
time T is the close of the 4h bar ending at T.

A day gets a row if it has at least MIN_BARS_PER_DAY = 1 traded bar. A daily kline exists
whenever the contract traded at all, so this matches v1's daily panel on listing, halt and
delisting days. Rolling 4h features keep their own minimum bar counts.

A coin that stops trading for more than MAX_EXIT_DELAY restarts as a new listing (`BNX-USD.2`).
Binance relists settled contracts under the same ticker after redenominations and token swaps, so
prices either side are not comparable (BNX x0.018, PUMP x0.11, AERGO x5.8).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.crypto_carry_v1.fetch_data import binance_to_dashboard_symbol

BAR = pd.Timedelta(hours=4)
DAY = pd.Timedelta(days=1)
ENTRY_OFFSET = pd.Timedelta(hours=40)  # D 00:00 -> D+1 16:00
EXIT_OFFSET = pd.Timedelta(hours=64)  # D 00:00 -> D+2 16:00
MAX_EXIT_DELAY = pd.Timedelta(days=5)
MIN_BARS_PER_DAY = 1
BARS_7D, BARS_30D = 42, 180
FEATURE_4H_COLS: tuple[str, ...] = (
    "ret_4h_last",
    "ret_12h_last",
    "funding_last",
    "basis_chg_24h",
    "taker_ratio_last_4h",
    "taker_ratio_last_12h",
    "vol_7d_4h",
    "vol_ratio_7d_30d",
    "downside_vol_7d_4h",
    "volume_surge",
    "max_4h_ret_7d",
)
BAR_COLUMNS = ("open_time", "close", "quote_volume", "count", "taker_buy_quote_volume")
PREMIUM_COLUMNS = ("open_time", "close")
FUNDING_COLUMNS = ("time", "interval_hours", "rate")


def _utc(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, utc=True).dt.as_unit("ns")


def _ns(times: pd.DatetimeIndex) -> np.ndarray:
    return times.as_unit("ns").asi8


class FundingBook:
    """Settlement lookups for one coin, including whether a window has all its settlements."""

    def __init__(self, funding: pd.DataFrame) -> None:
        frame = funding.drop_duplicates("time", keep="last").sort_values("time")
        self.times = _ns(pd.DatetimeIndex(_utc(frame["time"])))
        self.interval = frame["interval_hours"].to_numpy(dtype=np.float64) * 3_600e9
        self.cumsum = np.concatenate([[0.0], np.cumsum(frame["rate"].to_numpy(dtype=np.float64))])
        # A gap longer than both neighbours' own settlement interval means settlements are missing.
        # Using both allows for the coin moving between 1h, 4h and 8h.
        broken = np.zeros(len(self.times), dtype=np.int64)
        if len(self.times) > 1:
            allowed = np.maximum(self.interval[1:], self.interval[:-1])
            broken[1:] = np.diff(self.times) > allowed
        self.broken = np.concatenate([[0], np.cumsum(broken)])

    def window(self, start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(sum of known rates in (start, end], True where no settlement is missing)."""
        lo = np.searchsorted(self.times, start, side="right")
        hi = np.searchsorted(self.times, end, side="right")
        total = self.cumsum[hi] - self.cumsum[lo]
        n = len(self.times)
        if n == 0:
            return total, np.zeros(len(total), dtype=bool)
        # Check gaps from the last settlement <= start through the first one > end.
        last = np.minimum(hi, n - 1)
        no_gap = self.broken[last + 1] - self.broken[np.minimum(lo, last + 1)] == 0
        # With nothing after `end`, the next settlement must not have been due yet.
        prior = np.maximum(hi - 1, 0)
        tail_ok = (hi < n) | (self.times[prior] + self.interval[prior] > end)
        return total, (lo >= 1) & no_gap & tail_ok


def _daily_funding(funding: pd.DataFrame) -> pd.DataFrame:
    frame = funding.drop_duplicates("time", keep="last").sort_values("time")
    grouped = frame.groupby(_utc(frame["time"]).dt.floor("D"))["rate"]
    return pd.DataFrame({"funding_1d": grouped.sum(), "funding_last": grouped.last()})


def _four_hour_features(bars: pd.DataFrame, premium: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Features read at the D 20:00 bar (which closes at D+1 00:00), on a gap-preserving 4h grid."""
    grid = pd.date_range(days[0], days[-1] + DAY - BAR, freq="4h").as_unit("ns")
    g = bars.set_index("open_time").reindex(grid)
    basis = premium.set_index("open_time")["close"].reindex(grid)
    close = g["close"].astype(float)
    ret = close / close.shift(1) - 1.0

    quote_12h = g["quote_volume"].rolling(3, min_periods=1).sum()
    taker_12h = g["taker_buy_quote_volume"].rolling(3, min_periods=1).sum()
    vol_7d = ret.rolling(BARS_7D, min_periods=BARS_7D // 2).std()
    vol_30d = ret.rolling(BARS_30D, min_periods=BARS_30D // 2).std()
    downside = (ret.clip(upper=0.0) ** 2).rolling(BARS_7D, min_periods=BARS_7D // 2).mean() ** 0.5
    wide = pd.DataFrame(
        {
            "ret_4h_last": ret,
            "ret_12h_last": close / close.shift(3) - 1.0,
            "basis_chg_24h": basis - basis.shift(6),
            "taker_ratio_last_4h": g["taker_buy_quote_volume"] / g["quote_volume"],
            "taker_ratio_last_12h": taker_12h / quote_12h,
            "vol_7d_4h": vol_7d,
            "vol_ratio_7d_30d": vol_7d / vol_30d.replace(0.0, np.nan),
            "downside_vol_7d_4h": downside,
            "max_4h_ret_7d": ret.rolling(BARS_7D, min_periods=BARS_7D // 2).max(),
        }
    )
    out = wide.reindex(days + (DAY - BAR))
    out.index = days
    return out


def _execution_returns(
    bars: pd.DataFrame, book: FundingBook, days: pd.DatetimeIndex, data_end: pd.Timestamp
) -> tuple[np.ndarray, np.ndarray]:
    """(fwd_return, realized_return) for each day."""
    close_times = _ns(pd.DatetimeIndex(bars["open_time"] + BAR))
    close = bars["close"].to_numpy(dtype=np.float64)
    t1 = _ns(days + ENTRY_OFFSET)
    t2 = _ns(days + EXIT_OFFSET)
    n = len(close_times)

    entry_i = np.minimum(np.searchsorted(close_times, t1), n - 1)
    entry = np.where(close_times[entry_i] == t1, close[entry_i], np.nan)
    exit_i = np.searchsorted(close_times, t2)  # First close at or after T2.
    exit_c = np.minimum(exit_i, n - 1)
    on_time = np.where(close_times[exit_c] == t2, close[exit_c], np.nan)
    funding, complete = book.window(t1, t2)
    inside = t2 <= data_end.as_unit("ns").value

    fwd = np.where(complete & inside, on_time / entry - 1.0 - funding, np.nan)

    # Portfolio scoring only: first close within 5 days of T2, else the last close before T2.
    timely = (exit_i < n) & (close_times[exit_c] <= t2 + MAX_EXIT_DELAY.value)
    used = np.clip(np.where(timely, exit_c, exit_i - 1), 0, n - 1)
    known_funding, _ = book.window(t1, close_times[used])
    fallback = np.where(
        inside & (close_times[used] > t1), close[used] / entry - 1.0 - known_funding, np.nan
    )
    return fwd, np.where(np.isfinite(fwd), fwd, fallback)


def base_symbol(symbols: pd.Series) -> pd.Series:
    """Drop the relisting suffix: BNX-USD.2 -> BNX-USD."""
    return symbols.str.replace(r"\.\d+$", "", regex=True)


def build_symbol_days(
    raw_symbol: str,
    bars: pd.DataFrame,
    premium: pd.DataFrame,
    funding: pd.DataFrame,
    data_end: pd.Timestamp,
) -> pd.DataFrame:
    """Daily rows for one coin. `bars` must already exclude zero-volume (zombie) bars."""
    bars = bars.assign(open_time=_utc(bars["open_time"])).drop_duplicates("open_time", keep="last")
    bars = bars.sort_values("open_time").reset_index(drop=True)
    premium = premium.assign(open_time=_utc(premium["open_time"])).drop_duplicates("open_time", keep="last")
    funding = funding.assign(time=_utc(funding["time"]))
    for label, times in (("bar", bars["open_time"]), ("premium", premium["open_time"]), ("funding", funding["time"])):
        if len(times) and times.max() >= data_end:
            raise ValueError(f"{raw_symbol}: {label} data at or after {data_end.date()}")
    if bars.empty:
        return pd.DataFrame()

    listing = (bars["open_time"].diff() > MAX_EXIT_DELAY).cumsum() + 1
    symbol = binance_to_dashboard_symbol(raw_symbol)
    frames = [
        _build_listing(part.reset_index(drop=True), premium, funding, data_end).assign(
            raw_symbol=raw_symbol, symbol=symbol if number == 1 else f"{symbol}.{number}"
        )
        for number, part in bars.groupby(listing)
    ]
    return pd.concat(frames, ignore_index=True)


def _build_listing(
    bars: pd.DataFrame, premium: pd.DataFrame, funding: pd.DataFrame, data_end: pd.Timestamp
) -> pd.DataFrame:
    """Daily rows for one uninterrupted listing. Nothing carries over from an earlier one."""
    day = bars["open_time"].dt.floor("D")
    daily = bars.groupby(day).agg(
        close=("close", "last"),
        quote_volume=("quote_volume", "sum"),
        count=("count", "sum"),
        taker_buy_quote_volume=("taker_buy_quote_volume", "sum"),
        bars_1d=("close", "size"),
    )
    daily = daily.loc[daily["bars_1d"] >= MIN_BARS_PER_DAY]
    days = pd.DatetimeIndex(daily.index)

    daily["taker_buy_ratio"] = (daily["taker_buy_quote_volume"] / daily["quote_volume"]).clip(0.0, 1.0)
    daily["basis_close"] = premium.groupby(premium["open_time"].dt.floor("D"))["close"].last().reindex(days)
    daily = daily.join(_daily_funding(funding)).join(_four_hour_features(bars, premium, days))

    calendar = daily["quote_volume"].reindex(pd.date_range(days[0], days[-1], freq="D").as_unit("ns"))
    mean_30d = calendar.rolling(30, min_periods=10).mean().reindex(days)
    daily["volume_surge"] = daily["quote_volume"] / mean_30d.replace(0.0, np.nan)

    daily["fwd_return"], daily["realized_return"] = _execution_returns(
        bars, FundingBook(funding), days, data_end
    )
    daily.index.name = "timestamp"
    return daily.astype(np.float64).replace([np.inf, -np.inf], np.nan).reset_index()


def sort_panel(frames: list[pd.DataFrame]) -> pd.DataFrame:
    panel = pd.concat(frames, ignore_index=True)
    return panel.sort_values(["timestamp", "symbol"], kind="mergesort").reset_index(drop=True)


def synthetic_inputs(
    n_symbols: int = 14, n_days: int = 260, start: str = "2024-01-01", seed: int = 11
) -> dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """Deterministic 4h bars, premium and 8h funding for offline tests and --smoke."""
    rng = np.random.default_rng(seed)
    names = ["BTCUSDT", "ETHUSDT", *[f"SYN{i:02d}USDT" for i in range(n_symbols - 2)]]
    times = pd.date_range(start, periods=n_days * 6, freq="4h", tz="UTC").as_unit("ns")
    market = rng.normal(0.0, 0.008, size=len(times))
    out: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}
    for name in names:
        noise = 0.0 if name == "BTCUSDT" else 0.01
        price = 50.0 * np.exp(np.cumsum(market + rng.normal(0.0, noise, size=len(times))))
        quote = rng.uniform(2e6, 2e7, size=len(times))
        bars = pd.DataFrame(
            {
                "open_time": times,
                "close": price,
                "quote_volume": quote,
                "count": 1000.0,
                "taker_buy_quote_volume": quote * rng.uniform(0.4, 0.6, size=len(times)),
            }
        )
        premium = pd.DataFrame({"open_time": times, "close": rng.normal(0.0, 5e-4, size=len(times))})
        settlements = times[::2]
        funding = pd.DataFrame(
            {"time": settlements, "interval_hours": 8.0, "rate": rng.normal(1e-4, 3e-4, size=len(settlements))}
        )
        out[name] = (bars, premium, funding)
    return out


def build_synthetic_panel(n_symbols: int = 14, n_days: int = 260) -> pd.DataFrame:
    inputs = synthetic_inputs(n_symbols, n_days)
    data_end = max(bars["open_time"].max() for bars, _, _ in inputs.values()) + BAR
    return sort_panel([build_symbol_days(name, *frames, data_end) for name, frames in inputs.items()])
