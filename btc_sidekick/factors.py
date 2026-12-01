from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_research.validation import deflated_sharpe_ratio, purged_kfold_splits


def btc_factors(ohlcv: pd.DataFrame, dvol: pd.DataFrame | None = None) -> pd.DataFrame:
    df = ohlcv.sort_values("timestamp").reset_index(drop=True).copy()
    close = df["close"]
    df["log_return"] = np.log(close / close.shift(1))
    df["momentum_30"] = close / close.shift(30) - 1
    df["trend_50"] = close / close.rolling(50).mean() - 1
    df["realized_vol_30"] = df["log_return"].rolling(30).std() * np.sqrt(365)
    df["vol_regime"] = df["realized_vol_30"] / df["realized_vol_30"].rolling(180).median()
    if dvol is not None and not dvol.empty:
        d = dvol.copy()
        d["date"] = pd.to_datetime(d["timestamp"]).dt.normalize()
        df["date"] = pd.to_datetime(df["timestamp"]).dt.normalize()
        daily_dvol = d.groupby("date")["close"].last().rename("dvol")
        df = df.merge(daily_dvol, on="date", how="left").drop(columns=["date"])
        df["vrp"] = (df["dvol"] / 100.0) ** 2 - df["realized_vol_30"] ** 2
    return df


def funding_carry_factor(funding: pd.DataFrame) -> pd.Series:
    df = funding.copy()
    df["date"] = pd.to_datetime(df["timestamp"]).dt.normalize()
    daily = df.groupby("date")["interest_8h"].last()
    return (daily * 3 * 365).rename("funding_annualised")


def evaluate_factor(df: pd.DataFrame, factor: str, horizon=7, n_trials=1, cost_bps=10.0):
    work = df[[factor, "log_return"]].copy()
    work["forward"] = work["log_return"].shift(-horizon).rolling(horizon).sum().shift(-(horizon - 1))
    work = work.dropna()
    if len(work) < 100:
        raise ValueError("not enough observations to evaluate")
    signal = np.sign(work[factor])
    gross = signal * work["forward"]
    turnover = signal.diff().abs().fillna(0) / horizon
    net = gross - turnover * cost_bps / 10000.0
    sharpe = float(net.mean() / net.std(ddof=1) * np.sqrt(365 / horizon)) if net.std(ddof=1) > 0 else float("nan")
    ic = float(work[factor].corr(work["forward"], method="spearman"))
    dsr = deflated_sharpe_ratio(sharpe / np.sqrt(365 / horizon), n_trials=n_trials, n_obs=len(net))
    return {"factor": factor, "ic": ic, "sharpe_net": sharpe, "dsr": dsr, "n_obs": len(net)}


def purged_oos_sharpe(df: pd.DataFrame, factor: str, horizon=7):
    work = df[[factor, "log_return"]].dropna().reset_index(drop=True)
    forward = work["log_return"].shift(-horizon).rolling(horizon).sum().shift(-(horizon - 1))
    splits = purged_kfold_splits(len(work), n_splits=5, embargo=horizon, label_horizon=horizon)
    oos = []
    for _, test in splits:
        signal = np.sign(work[factor].iloc[test])
        oos.extend((signal * forward.iloc[test]).dropna().tolist())
    oos = np.array(oos)
    if len(oos) < 20 or oos.std(ddof=1) == 0:
        return float("nan")
    return float(oos.mean() / oos.std(ddof=1) * np.sqrt(365 / horizon))
