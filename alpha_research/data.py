from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import yfinance as yf

log = logging.getLogger(__name__)


def download_prices(tickers, start, end=None) -> pd.DataFrame:
    data = yf.download(list(tickers), start=start, end=end, auto_adjust=True, progress=False, group_by="ticker")
    frames = {}
    for tk in tickers:
        try:
            frames[tk] = data[tk]["Close"] if len(tickers) > 1 else data["Close"]
        except Exception as e:
            log.warning("no prices for %s: %s", tk, e)
    prices = pd.DataFrame(frames).sort_index()
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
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


def fetch_fundamentals_yfinance(tickers, lag_days=90) -> pd.DataFrame:
    rows = []
    for tk in tickers:
        try:
            t = yf.Ticker(tk)
            bs = t.balance_sheet
            inc = t.financials
            if bs is None or bs.empty:
                continue
            for col in bs.columns:
                def get(df, names):
                    for n in names:
                        if n in df.index:
                            v = df.loc[n, col]
                            return float(v) if pd.notna(v) else np.nan
                    return np.nan

                rows.append({
                    "ticker": tk,
                    "period_end": pd.to_datetime(col),
                    "available_date": pd.to_datetime(col) + pd.Timedelta(days=lag_days),
                    "total_assets": get(bs, ["Total Assets"]),
                    "total_equity": get(bs, ["Stockholders Equity", "Total Equity Gross Minority Interest"]),
                    "total_debt": get(bs, ["Total Debt"]),
                    "gross_profit": get(inc, ["Gross Profit"]),
                    "ebit": get(inc, ["EBIT", "Operating Income"]),
                    "net_income": get(inc, ["Net Income"]),
                })
        except Exception as e:
            log.warning("fundamentals failed for %s: %s", tk, e)
    return pd.DataFrame(rows)


def market_cap_proxy(prices, shares_panel):
    return prices * shares_panel
