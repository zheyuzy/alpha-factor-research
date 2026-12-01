import numpy as np
import pandas as pd

from btc_sidekick.factors import btc_factors, evaluate_factor, purged_oos_sharpe


def _btc_ohlcv(n=900, seed=0, drift=0.0008):
    rng = np.random.default_rng(seed)
    rets = rng.normal(drift, 0.03, n)
    close = 30000 * np.exp(np.cumsum(rets))
    dates = pd.date_range("2022-01-01", periods=n, freq="D", tz="UTC")
    return pd.DataFrame({
        "timestamp": dates, "open": close, "high": close * 1.02,
        "low": close * 0.98, "close": close, "volume": 1000.0,
    })


def test_btc_factors_columns_and_vrp():
    ohlcv = _btc_ohlcv()
    dvol = pd.DataFrame({
        "timestamp": ohlcv["timestamp"],
        "open": 60.0, "high": 61.0, "low": 59.0, "close": 60.0,
    })
    out = btc_factors(ohlcv, dvol)
    assert {"momentum_30", "trend_50", "realized_vol_30", "vol_regime", "vrp"} <= set(out.columns)
    assert out["realized_vol_30"].dropna().gt(0).all()


def test_evaluate_factor_on_momentum_data():
    rng = np.random.default_rng(1)
    n = 900
    signal = np.zeros(n)
    for t in range(1, n):
        signal[t] = 0.95 * signal[t - 1] + rng.normal(0, 1)
    rets = 0.004 * signal + rng.normal(0, 0.02, n)
    close = 30000 * np.exp(np.cumsum(rets))
    dates = pd.date_range("2022-01-01", periods=n, freq="D", tz="UTC")
    ohlcv = pd.DataFrame({"timestamp": dates, "open": close, "high": close, "low": close, "close": close, "volume": 1.0})
    df = btc_factors(ohlcv)
    df["planted"] = signal
    res = evaluate_factor(df, "planted", horizon=7, n_trials=5)
    assert res["ic"] > 0.1
    assert res["sharpe_net"] > 0
    assert 0.0 <= res["dsr"] <= 1.0


def test_purged_oos_sharpe_runs():
    df = btc_factors(_btc_ohlcv(seed=2))
    value = purged_oos_sharpe(df, "momentum_30", horizon=7)
    assert np.isfinite(value)
