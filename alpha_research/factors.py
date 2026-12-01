from __future__ import annotations

import numpy as np
import pandas as pd


def zscore_cs(df):
    return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1).replace(0, np.nan), axis=0)


def winsorize_cs(df, limits=(0.01, 0.99)):
    lo = df.quantile(limits[0], axis=1)
    hi = df.quantile(limits[1], axis=1)
    return df.clip(lower=lo, upper=hi, axis=0)


def momentum_12_1(prices, lookback=252, skip=21):
    return prices.shift(skip) / prices.shift(lookback) - 1.0


def value_factor(prices, book_equity_panel, shares_panel=None):
    if shares_panel is not None:
        return book_equity_panel / (prices * shares_panel)
    return book_equity_panel / prices


def quality_factor(gross_profit_panel, total_assets_panel, ebit_panel=None, total_equity_panel=None):
    parts = [gross_profit_panel / total_assets_panel]
    if ebit_panel is not None and total_equity_panel is not None:
        parts.append(ebit_panel / total_equity_panel)
    return sum(zscore_cs(winsorize_cs(p)) for p in parts) / len(parts)


def build_factors(prices, fundamentals=None, lag_days=90):
    from .data import pit_fundamental_panel

    out = {"momentum": zscore_cs(winsorize_cs(momentum_12_1(prices)))}
    if fundamentals is not None and not fundamentals.empty:
        dates = prices.index
        tickers = list(prices.columns)
        be = pit_fundamental_panel(fundamentals, dates, tickers, "total_equity", lag_days)
        ta = pit_fundamental_panel(fundamentals, dates, tickers, "total_assets", lag_days)
        gp = pit_fundamental_panel(fundamentals, dates, tickers, "gross_profit", lag_days)
        ebit = pit_fundamental_panel(fundamentals, dates, tickers, "ebit", lag_days)
        out["value"] = zscore_cs(winsorize_cs(value_factor(prices, be)))
        out["quality"] = quality_factor(gp, ta, ebit, be)
    return out
