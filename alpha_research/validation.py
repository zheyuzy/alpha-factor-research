from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.stats import norm


def purged_kfold_splits(n_samples, n_splits=5, embargo=0, label_horizon=1):
    indices = np.arange(n_samples)
    folds = np.array_split(indices, n_splits)
    splits = []
    for test in folds:
        test_start, test_end = test[0], test[-1]
        purge_end = test_start
        embargo_end = test_end + embargo
        train = np.concatenate([
            indices[: max(0, purge_end - label_horizon + 1)],
            indices[min(n_samples, embargo_end + 1):],
        ])
        train = train[(train < test_start - label_horizon + 1) | (train > embargo_end)]
        splits.append((train, test))
    return splits


def deflated_sharpe_ratio(sharpe, n_trials, n_obs, skew=0.0, kurtosis=3.0, sharpe_std=None):
    if n_trials < 1 or n_obs < 2:
        raise ValueError("n_trials >= 1 and n_obs >= 2 required")
    euler_gamma = 0.5772156649
    if sharpe_std is None:
        sharpe_std = np.sqrt((1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe**2) / (n_obs - 1))
    if n_trials == 1:
        expected_max = 0.0
    else:
        z1 = norm.ppf(1 - 1.0 / n_trials)
        z2 = norm.ppf(1 - 1.0 / (n_trials * np.e))
        expected_max = sharpe_std * ((1 - euler_gamma) * z1 + euler_gamma * z2)
    if sharpe_std == 0:
        return float("nan")
    return float(norm.cdf((sharpe - expected_max) / sharpe_std))


def probability_of_backtest_overfitting(returns_matrix, n_blocks=8):
    R = np.asarray(returns_matrix, dtype=float)
    if R.ndim != 2 or R.shape[1] < 2:
        raise ValueError("returns_matrix must be 2D with at least 2 strategies")
    if n_blocks % 2 != 0:
        raise ValueError("n_blocks must be even")
    blocks = np.array_split(np.arange(R.shape[0]), n_blocks)
    lambdas = []
    for in_blocks in itertools.combinations(range(n_blocks), n_blocks // 2):
        out_blocks = [b for b in range(n_blocks) if b not in in_blocks]
        is_idx = np.concatenate([blocks[b] for b in in_blocks])
        oos_idx = np.concatenate([blocks[b] for b in out_blocks])

        def sharpe(idx):
            sub = R[idx]
            std = sub.std(axis=0, ddof=1)
            return np.where(std > 0, sub.mean(axis=0) / np.where(std > 0, std, 1), -np.inf)

        is_sr = sharpe(is_idx)
        oos_sr = sharpe(oos_idx)
        best = int(np.argmax(is_sr))
        rank = float((oos_sr < oos_sr[best]).sum() + 1)
        omega = rank / (R.shape[1] + 1)
        lambdas.append(np.log(omega / (1 - omega)))
    lambdas = np.array(lambdas)
    return float((lambdas < 0).mean())


def ic_decay(signal, forward_returns_by_horizon):
    from .metrics import information_coefficient

    rows = {}
    for horizon, fwd in forward_returns_by_horizon.items():
        ic = information_coefficient(signal, fwd)
        rows[horizon] = float(ic.mean()) if len(ic) else np.nan
    decay = pd.Series(rows).sort_index()
    half_life = np.nan
    if len(decay.dropna()) >= 2 and decay.iloc[0] > 0:
        target = decay.iloc[0] / 2
        below = decay[decay <= target]
        if len(below):
            half_life = float(below.index[0])
    return decay, half_life
