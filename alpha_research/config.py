from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    tickers: tuple[str, ...] = ("AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "JPM", "XOM", "UNH", "JNJ", "V", "PG", "HD", "MA", "AVGO", "COST", "MRK", "PEP", "KO", "WMT", "BAC", "CRM", "NFLX", "ADBE", "TMO", "ACN", "LIN", "MCD", "ABT", "DHR", "TXN", "NEE", "PM", "UNP", "HON", "IBM", "AMGN", "LOW", "SBUX", "INTU", "CAT", "DE", "BA", "GE", "GS", "MS", "BLK", "AXP", "SPGI", "BKNG")
    start: str = "2015-01-01"
    end: str | None = None
    rebalance: str = "ME"
    n_quantiles: int = 5
    cost_bps: float = 10.0
    output_dir: Path = Path("output")
    fundamentals_csv: Path | None = Path("examples/fundamentals.csv")
    filing_lag_days: int = 90
    risk_free_rate: float = 0.0


DEFAULT_CONFIG = Config()
