import numpy as np
import pandas as pd
import pytest

from alpha_research.validation import (
    deflated_sharpe_ratio,
    ic_decay,
    probability_of_backtest_overfitting,
    purged_kfold_splits,
)


def test_purged_kfold_no_overlap_and_embargo():
    splits = purged_kfold_splits(100, n_splits=5, embargo=3, label_horizon=5)
    for train, test in splits:
        assert len(set(train) & set(test)) == 0
        gap_before = test[0] - train[train < test[0]].max() if (train < test[0]).any() else None
        if gap_before is not None:
            assert gap_before >= 5
        after = train[train > test[-1]]
        if len(after):
            assert after.min() - test[-1] > 3


def test_deflated_sharpe_penalises_many_trials():
    few = deflated_sharpe_ratio(0.5, n_trials=1, n_obs=250)
    many = deflated_sharpe_ratio(0.5, n_trials=1000, n_obs=250)
    assert few > many
    assert 0.0 <= many <= 1.0


def test_deflated_sharpe_strong_signal_survives():
    assert deflated_sharpe_ratio(3.0, n_trials=50, n_obs=1000) > 0.95


def test_pbo_high_for_noise_strategies():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.01, size=(800, 20))
    assert probability_of_backtest_overfitting(noise, n_blocks=8) > 0.3


def test_pbo_low_when_one_strategy_genuinely_best():
    rng = np.random.default_rng(0)
    R = rng.normal(0, 0.01, size=(800, 10))
    R[:, 0] += 0.002
    assert probability_of_backtest_overfitting(R, n_blocks=8) < 0.2


def test_ic_decay_half_life():
    idx = pd.bdate_range("2020-01-01", periods=300)
    tickers = [f"T{i}" for i in range(30)]
    rng = np.random.default_rng(1)
    signal = pd.DataFrame(rng.normal(size=(300, 30)), index=idx, columns=tickers)
    fwd = {}
    for h, strength in [(1, 1.0), (5, 0.6), (10, 0.3), (20, 0.1)]:
        fwd[h] = strength * signal + rng.normal(scale=1.5, size=(300, 30))
    decay, half_life = ic_decay(signal, fwd)
    assert decay.iloc[0] > decay.iloc[-1]
    assert half_life in (5, 10, 20)
