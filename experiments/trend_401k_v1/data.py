"""US and foreign daily series for trend_401k_v1.

Usage (once): python -m experiments.trend_401k_v1.data
"""

from __future__ import annotations

import io
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from fund_backtests import IRX  # noqa: E402
from reentry_foreign import END as FOREIGN_END  # noqa: E402
from reentry_foreign import MARKETS, file_name, market_cash, slice_close  # noqa: E402
from src.fund_backtest import FUNDS_DIR, cash_returns, load_fund, splice  # noqa: E402

MONTHLY_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip"
MONTHLY_FILE = "french_monthly_rf.parquet"


def parse_monthly_rf(text: str) -> pd.Series:
    """Monthly T-bill return as a decimal, from the monthly block (YYYYMM rows) of the French factor file."""
    rows = re.findall(r"^\s*(\d{6})\s*,\s*[-\d.]+\s*,\s*[-\d.]+\s*,\s*[-\d.]+\s*,\s*([-\d.]+)\s*$", text, flags=re.M)
    s = pd.Series({pd.Period(f"{m[:4]}-{m[4:]}", "M"): float(v) / 100.0 for m, v in rows}, name="rf")
    if len(s) < 700 or str(s.index[0]) != "1926-07" or len(s) != s.index[-1].ordinal - s.index[0].ordinal + 1:
        raise ValueError(f"unexpected French monthly file: {len(s)} months")
    if not s.between(-0.01, 0.03).all():
        raise ValueError("T-bill return outside -1%..3% a month")
    return s


def fetch_monthly_rf(funds_dir: Path = FUNDS_DIR) -> pd.Series:
    with urllib.request.urlopen(MONTHLY_URL, timeout=60) as resp:  # noqa: S310 - fixed https URL
        archive = zipfile.ZipFile(io.BytesIO(resp.read()))
    s = parse_monthly_rf(archive.read(archive.namelist()[0]).decode("latin-1"))
    out = s.rename_axis("month").reset_index()
    out["month"] = out["month"].astype(str)
    out.to_parquet(funds_dir / MONTHLY_FILE, index=False)
    return s


def monthly_to_daily(monthly: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """Spread each month's return evenly over its sessions, so the month compounds to the published figure."""
    p = dates.to_period("M")
    n = pd.Series(1, index=dates).groupby(p).transform("sum").to_numpy()
    rf = monthly.reindex(p).to_numpy(dtype=np.float64)
    return pd.Series((1.0 + rf) ** (1.0 / n) - 1.0, index=dates, name="cash")


def load_us(funds_dir: Path = FUNDS_DIR) -> pd.DataFrame:
    """Daily `stock`, `bonds` and `cash` returns on the French calendar."""
    french = pd.read_parquet(funds_dir / "french_daily.parquet")
    stock = pd.Series(french["mkt"].to_numpy(dtype=np.float64), index=pd.DatetimeIndex(french["Date"]).normalize())
    m = pd.read_parquet(funds_dir / MONTHLY_FILE)
    monthly = pd.Series(m["rf"].to_numpy(), index=pd.PeriodIndex(m["month"], freq="M"))
    irx = load_fund(IRX, funds_dir)["Close"]

    cash = monthly_to_daily(monthly, stock.index)
    late = stock.index[stock.index > irx.index[0]]
    cash.loc[late] = cash_returns(irx, late).to_numpy()

    level = (1.0 + splice(load_fund("BND", funds_dir), load_fund("VBMFX", funds_dir))["total"]).cumprod()
    level = level.reindex(level.index.union(stock.index)).ffill().reindex(stock.index)
    bonds = level.pct_change(fill_method=None)
    out = pd.DataFrame({"stock": stock, "bonds": bonds.fillna(cash), "cash": cash})
    if not out.index.is_monotonic_increasing or out.index.has_duplicates or not np.isfinite(out.to_numpy()).all():
        raise ValueError("US series is unsorted, duplicated or incomplete")
    return out


def load_foreign(us_cash: pd.Series, funds_dir: Path = FUNDS_DIR) -> dict[str, pd.DataFrame]:
    """The same three columns per market. Bonds are US T-bills, because no local bond data is held."""
    level = (1.0 + us_cash).cumprod()
    out = {}
    for label, (symbol, start) in MARKETS.items():
        close = slice_close(pd.read_parquet(funds_dir / "foreign" / file_name(symbol)), label, start, FOREIGN_END)
        cash = market_cash(pd.DatetimeIndex(close.index), level)
        out[label] = pd.DataFrame({"stock": close.pct_change(fill_method=None).fillna(0.0), "bonds": cash, "cash": cash})
    return out


if __name__ == "__main__":
    rf = fetch_monthly_rf()
    print(f"{len(rf)} months, {rf.index[0]} to {rf.index[-1]}")
