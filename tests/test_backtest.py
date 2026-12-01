import numpy as np
import pandas as pd

from alpha_research.backtest import backtest_factor
from alpha_research.metrics import max_drawdown, sharpe_ratio
from alpha_research.portfolio import quantile_weights


def make_prices(n=300, n_tk=20):
    idx = pd.bdate_range("2021-01-01", periods=n)
    rng = np.random.default_rng(2)
    return pd.DataFrame({f"T{i}": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))) for i in range(n_tk)}, index=idx)


def test_quantile_weights_long_short_sums():
    s = pd.Series(np.arange(20, dtype=float), index=[f"T{i}" for i in range(20)])
    w = quantile_weights(s, n_quantiles=5)
    assert w[w > 0].sum() == 1.0
    assert w[w < 0].sum() == -1.0
    assert (w == 0).sum() == 12


def test_backtest_costs_reduce_returns():
    prices = make_prices()
    signal = prices.pct_change(21)
    free = backtest_factor(prices, signal, cost_bps=0.0)
    costly = backtest_factor(prices, signal, cost_bps=50.0)
    assert costly["returns"].sum() <= free["returns"].sum()
    assert (costly["turnover"] >= 0).all()


def test_sharpe_and_drawdown_known():
    r = pd.Series([0.01, -0.02, 0.03, 0.0])
    assert np.isfinite(sharpe_ratio(r))
    assert max_drawdown(pd.Series([0.1, -0.5])) < -0.4
