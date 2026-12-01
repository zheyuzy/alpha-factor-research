from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def sharpe_ratio(returns, periods_per_year=252, rf=0.0):
    r = returns.dropna()
    excess = r - rf / periods_per_year
    if len(r) < 2 or excess.std() == 0:
        return np.nan
    return float(excess.mean() / excess.std() * np.sqrt(periods_per_year))


def annualized_return(returns, periods_per_year=252):
    r = returns.dropna()
    if len(r) == 0:
        return np.nan
    return float((1 + r).prod() ** (periods_per_year / len(r)) - 1)


def max_drawdown(returns):
    eq = (1 + returns.fillna(0)).cumprod()
    return float((eq / eq.cummax() - 1).min())


def information_coefficient(signal, forward_returns):
    ics = []
    for d in signal.index:
        if d not in forward_returns.index:
            continue
        x = signal.loc[d]
        y = forward_returns.loc[d]
        m = x.notna() & y.notna()
        if m.sum() >= 5:
            ic, _ = spearmanr(x[m], y[m])
            ics.append((d, ic))
    return pd.Series(dict(ics)).sort_index()


def ic_summary(ic):
    ic = ic.dropna()
    return {
        "mean_ic": float(ic.mean()) if len(ic) else np.nan,
        "ic_ir": float(ic.mean() / ic.std()) if len(ic) > 1 and ic.std() != 0 else np.nan,
        "pct_positive": float((ic > 0).mean()) if len(ic) else np.nan,
        "n": int(len(ic)),
    }


def factor_correlations(factors):
    names = list(factors)
    out = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            cors = [factors[a].loc[d].corr(factors[b].loc[d]) for d in factors[a].index if d in factors[b].index]
            out.loc[a, b] = pd.Series(cors).mean()
    return out


def summary_table(results):
    rows = {}
    for name, res in results.items():
        r = res["returns"]
        ic = ic_summary(res["ic"])
        rows[name] = {
            "ann_return": annualized_return(r),
            "sharpe": sharpe_ratio(r),
            "max_dd": max_drawdown(r),
            "avg_turnover": float(res["turnover"].mean()) if len(res["turnover"]) else np.nan,
            "mean_ic": ic["mean_ic"],
            "ic_ir": ic["ic_ir"],
        }
    return pd.DataFrame(rows).T
