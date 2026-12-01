from __future__ import annotations

import numpy as np
import pandas as pd


def quantile_weights(signal_row, n_quantiles=5):
    s = signal_row.dropna()
    w = pd.Series(0.0, index=signal_row.index)
    if len(s) < n_quantiles * 2:
        return w
    try:
        q = pd.qcut(s, n_quantiles, labels=False, duplicates="drop")
    except ValueError:
        return w
    top = q[q == q.max()].index
    bot = q[q == q.min()].index
    if len(top) == 0 or len(bot) == 0:
        return w
    w.loc[top] = 1.0 / len(top)
    w.loc[bot] = -1.0 / len(bot)
    return w


def weights_over_time(signal, rebalance_dates, n_quantiles=5):
    rows = {d: quantile_weights(signal.loc[d], n_quantiles) for d in rebalance_dates if d in signal.index}
    return pd.DataFrame(rows).T.reindex(columns=signal.columns).fillna(0.0)


def turnover(weights):
    return weights.diff().abs().sum(axis=1) / 2.0


def rebalance_dates(index, freq="ME"):
    return index.to_series().groupby(pd.Grouper(freq=freq)).last().dropna().index
