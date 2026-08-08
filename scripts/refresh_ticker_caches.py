"""
Force-refresh stale tech_training_data parquet caches for one or more tickers.

get_tech_training_data() (src/market_data.py) has no staleness check for daily bars -- a cached
parquet is used as-is forever unless refresh=True is passed, which triggers a full re-download
from 2015-01-01 via Yahoo Finance (not incremental). This script wraps that call per ticker,
refreshing whichever cache variant(s) (raw and/or _stationary) already exist on disk for that
ticker rather than inventing new ones. News sentiment is left untouched (news_refresh=False) --
it's a separate staleness concern with its own API cost (Gemini/Ollama).

Usage:
    .venv/Scripts/python.exe scripts/refresh_ticker_caches.py
    .venv/Scripts/python.exe scripts/refresh_ticker_caches.py --tickers nvda,amd,mu
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.market_data import get_cache_path_for_ticker, get_tech_training_data  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Force-refresh stale OHLCV parquet caches for one or more tickers")
    parser.add_argument("--tickers", type=str, default="nvda,amd,mu", help="Comma-separated ticker preset keys")
    return parser.parse_args()


def refresh_ticker(ticker: str) -> list[str]:
    refreshed = []
    for stationary in (False, True):
        cache_path = get_cache_path_for_ticker(ticker, stationary=stationary)
        if not cache_path.exists():
            continue
        print(f"Refreshing {cache_path.name} ...")
        get_tech_training_data(
            ticker_preset=ticker,
            refresh=True,
            include_news=True,
            news_refresh=False,
            use_stationary_features=stationary,
        )
        refreshed.append(cache_path.name)
    return refreshed


def main() -> int:
    args = parse_args()
    tickers = [t.strip().lower() for t in args.tickers.split(",") if t.strip()]

    all_refreshed = []
    for ticker in tickers:
        refreshed = refresh_ticker(ticker)
        if not refreshed:
            print(f"No existing cache files found for ticker={ticker}; nothing refreshed.")
        all_refreshed.extend(refreshed)

    print(f"\nRefreshed {len(all_refreshed)} cache file(s): {', '.join(all_refreshed)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
