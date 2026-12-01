import numpy as np
import pandas as pd

from alpha_research.data import pit_fundamental_panel
from alpha_research.factors import build_factors, momentum_12_1, zscore_cs


def make_prices(n=400, tickers=("A", "B", "C")):
    idx = pd.bdate_range("2020-01-01", periods=n)
    rng = np.random.default_rng(1)
    data = {}
    for tk in tickers:
        data[tk] = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame(data, index=idx)


def test_momentum_skips_recent_month():
    prices = make_prices()
    mom = momentum_12_1(prices, lookback=252, skip=21)
    expected = prices.iloc[300 - 21] / prices.iloc[300 - 252] - 1
    assert np.allclose(mom.iloc[300], expected, equal_nan=True)
    assert mom.iloc[:252].isna().all().all()


def test_zscore_cs_zero_mean():
    df = pd.DataFrame({"A": [1.0, 2.0], "B": [2.0, 4.0], "C": [3.0, 6.0]})
    z = zscore_cs(df)
    assert np.allclose(z.mean(axis=1), 0.0)


def test_pit_panel_no_lookahead():
    dates = pd.bdate_range("2024-01-01", periods=200)
    f = pd.DataFrame({
        "ticker": ["A"],
        "period_end": [pd.Timestamp("2023-12-31")],
        "available_date": [pd.Timestamp("2024-03-31")],
        "total_assets": [100.0],
    })
    panel = pit_fundamental_panel(f, dates, ["A"], "total_assets")
    assert panel.loc[panel.index < "2024-03-31", "A"].isna().all()
    assert (panel.loc[panel.index >= "2024-03-31", "A"] == 100.0).all()


def test_build_factors_momentum_only():
    factors = build_factors(make_prices())
    assert set(factors) == {"momentum"}
