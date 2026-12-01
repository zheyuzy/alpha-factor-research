from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .alpaca_client import close_panel

log = logging.getLogger(__name__)


def download_prices(tickers, start, end=None) -> pd.DataFrame:
    prices = close_panel(list(tickers), start, end, adjustment="all")
    if prices.empty:
        log.warning("no prices returned for %s", tickers)
        return prices
    return prices.dropna(how="all")


def daily_returns(prices):
    return prices.pct_change()


def load_fundamentals_csv(path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["period_end", "available_date"])
    return df.sort_values(["ticker", "period_end"])


def pit_fundamental_panel(fundamentals, dates, tickers, field, lag_days=90) -> pd.DataFrame:
    panel = pd.DataFrame(index=dates, columns=tickers, dtype=float)
    if fundamentals is None or fundamentals.empty:
        return panel
    f = fundamentals.copy()
    if "available_date" not in f or f["available_date"].isna().all():
        f["available_date"] = f["period_end"] + pd.Timedelta(days=lag_days)
    for tk in tickers:
        sub = f[f["ticker"] == tk].sort_values("available_date")
        if sub.empty:
            continue
        s = pd.Series(sub[field].values, index=pd.to_datetime(sub["available_date"]))
        s = s[~s.index.duplicated(keep="last")].reindex(dates.union(s.index)).ffill().reindex(dates)
        panel[tk] = s.values
    return panel


def fetch_fundamentals(tickers, lag_days=90) -> pd.DataFrame:
    raise NotImplementedError(
        "Alpaca's market-data API has no fundamentals endpoint. "
        "Supply fundamentals via load_fundamentals_csv (see examples/fundamentals.csv)."
    )


def market_cap_proxy(prices, shares_panel):
    return prices * shares_panel
