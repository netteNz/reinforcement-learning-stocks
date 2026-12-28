"""Fixed 50-stock domestic US equity universe across all 11 GICS sectors.

Interleaved round-robin by sector with both large- and mid-cap domestic 10-K/10-Q
filers (no foreign ADRs, no dot-tickers, no recent CIK reorganizations such as
BLK's 2024 GIP holding-company swap). Consequently:
  - UNIVERSE_25 = UNIVERSE_50[:25] covers all 11 GICS sectors (2–3 tickers each).
  - Expanding from 25 -> 50 reuses 100% of cached EDGAR and price artifacts.
"""

from __future__ import annotations

# Order: round 1 (11), round 2 mid-cap tilt (11), round 3 partial (3) => 25,
# then round 3 rest (8), round 4 (11), round 5 (6) => 50.
UNIVERSE_50: tuple[str, ...] = (
    # Round 1 — 1 per GICS sector (indices 0..10)
    "AAPL",   # Information Technology
    "JNJ",    # Health Care
    "JPM",    # Financials
    "HD",     # Consumer Discretionary
    "CAT",    # Industrials
    "XOM",    # Energy
    "PG",     # Consumer Staples
    "GOOGL",  # Communication Services
    "NEE",    # Utilities
    "AMT",    # Real Estate
    "APD",    # Materials
    # Round 2 — mid-cap tilt, 2nd per GICS sector (indices 11..21)
    "KEYS",   # Information Technology (mid/large)
    "DGX",    # Health Care (mid)
    "FITB",   # Financials (mid)
    "DRI",    # Consumer Discretionary (mid)
    "DOV",    # Industrials (mid)
    "DVN",    # Energy (mid)
    "CLX",    # Consumer Staples (mid)
    "TTWO",   # Communication Services (mid)
    "ATO",    # Utilities (mid)
    "MAA",    # Real Estate (mid)
    "RPM",    # Materials (mid)
    # Round 3 (partial) — rounds out UNIVERSE_25 (indices 22..24)
    "AMD",    # Information Technology
    "DXCM",   # Health Care
    "RJF",    # Financials (mid)
    # Round 3 (remainder) — indices 25..32
    "POOL",   # Consumer Discretionary (mid)
    "XYL",    # Industrials (mid)
    "VLO",    # Energy
    "SFM",    # Consumer Staples (mid)
    "NYT",    # Communication Services (mid)
    "PNW",    # Utilities (mid)
    "STAG",   # Real Estate (mid)
    "FMC",    # Materials (mid)
    # Round 4 — indices 33..43
    "NTAP",   # Information Technology (mid)
    "ISRG",   # Health Care
    "TROW",   # Financials (mid)
    "MCD",    # Consumer Discretionary
    "UNP",    # Industrials
    "COP",    # Energy
    "COST",   # Consumer Staples
    "CMCSA",  # Communication Services
    "SO",     # Utilities
    "PLD",    # Real Estate
    "NUE",    # Materials
    # Round 5 — remaining 5-ticker sectors (indices 44..49)
    "AKAM",   # Information Technology (mid)
    "HCA",    # Health Care
    "CME",    # Financials
    "FIVE",   # Consumer Discretionary (mid)
    "GNRC",   # Industrials (mid)
    "HAL",    # Energy
)

UNIVERSE_25: tuple[str, ...] = UNIVERSE_50[:25]

SECTOR_MAP: dict[str, str] = {
    # Information Technology (5)
    "AAPL": "Information Technology",
    "KEYS": "Information Technology",
    "AMD": "Information Technology",
    "NTAP": "Information Technology",
    "AKAM": "Information Technology",
    # Health Care (5)
    "JNJ": "Health Care",
    "DGX": "Health Care",
    "DXCM": "Health Care",
    "ISRG": "Health Care",
    "HCA": "Health Care",
    # Financials (5)
    "JPM": "Financials",
    "FITB": "Financials",
    "RJF": "Financials",
    "TROW": "Financials",
    "CME": "Financials",
    # Consumer Discretionary (5)
    "HD": "Consumer Discretionary",
    "DRI": "Consumer Discretionary",
    "POOL": "Consumer Discretionary",
    "MCD": "Consumer Discretionary",
    "FIVE": "Consumer Discretionary",
    # Industrials (5)
    "CAT": "Industrials",
    "DOV": "Industrials",
    "XYL": "Industrials",
    "UNP": "Industrials",
    "GNRC": "Industrials",
    # Energy (5)
    "XOM": "Energy",
    "DVN": "Energy",
    "VLO": "Energy",
    "COP": "Energy",
    "HAL": "Energy",
    # Consumer Staples (4)
    "PG": "Consumer Staples",
    "CLX": "Consumer Staples",
    "SFM": "Consumer Staples",
    "COST": "Consumer Staples",
    # Communication Services (4)
    "GOOGL": "Communication Services",
    "TTWO": "Communication Services",
    "NYT": "Communication Services",
    "CMCSA": "Communication Services",
    # Utilities (4)
    "NEE": "Utilities",
    "ATO": "Utilities",
    "PNW": "Utilities",
    "SO": "Utilities",
    # Real Estate (4)
    "AMT": "Real Estate",
    "MAA": "Real Estate",
    "STAG": "Real Estate",
    "PLD": "Real Estate",
    # Materials (4)
    "APD": "Materials",
    "RPM": "Materials",
    "FMC": "Materials",
    "NUE": "Materials",
}


def get_universe(size: int = 25) -> tuple[str, ...]:
    """Return the leading `size` tickers from the sector-interleaved UNIVERSE_50."""
    if size < 1 or size > len(UNIVERSE_50):
        raise ValueError(f"size must be in [1, {len(UNIVERSE_50)}], got {size}")
    return UNIVERSE_50[:size]
