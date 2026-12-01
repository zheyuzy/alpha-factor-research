from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import information_coefficient
from .portfolio import rebalance_dates, turnover, weights_over_time


def backtest_factor(prices, signal, n_quantiles=5, cost_bps=10.0, freq="ME"):
    rets = prices.pct_change()
    dates = rebalance_dates(prices.index, freq)
    W = weights_over_time(signal, dates, n_quantiles)
    W_daily = W.reindex(prices.index).ffill().fillna(0.0).shift(1).fillna(0.0)
    gross = (W_daily * rets).sum(axis=1)
    turn = turnover(W).reindex(prices.index).fillna(0.0)
    net = gross - turn * (cost_bps / 10000.0)
    fwd = rets.shift(-21)
    ic = information_coefficient(signal.reindex(dates), fwd.reindex(dates))
    return {"returns": net, "gross_returns": gross, "weights": W, "turnover": turnover(W), "ic": ic}


def backtest_all(prices, factors, **kw):
    return {k: backtest_factor(prices, v, **kw) for k, v in factors.items()}
