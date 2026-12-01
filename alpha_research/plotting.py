from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cumulative(results, outdir):
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, res in results.items():
        (1 + res["returns"].fillna(0)).cumprod().plot(ax=ax, label=name)
    ax.set_title("Long-short quintile cumulative return (net of costs)")
    ax.set_ylabel("Growth of $1")
    ax.legend()
    ax.grid(True, alpha=0.3)
    _save(fig, Path(outdir) / "cumulative_returns.png")


def plot_ic(results, outdir):
    fig, axes = plt.subplots(len(results), 1, figsize=(10, 3 * len(results)), sharex=True)
    if len(results) == 1:
        axes = [axes]
    for ax, (name, res) in zip(axes, results.items()):
        res["ic"].plot(ax=ax, marker="o", ms=3)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(f"{name}: monthly rank IC")
        ax.grid(True, alpha=0.3)
    _save(fig, Path(outdir) / "ic_timeseries.png")


def plot_turnover(results, outdir):
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, res in results.items():
        res["turnover"].plot(ax=ax, label=name)
    ax.set_title("One-way turnover per rebalance")
    ax.legend()
    ax.grid(True, alpha=0.3)
    _save(fig, Path(outdir) / "turnover.png")


def plot_factor_correlations(corr, outdir):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=30, ha="left")
    ax.set_yticks(range(len(corr)))
    ax.set_yticklabels(corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax)
    ax.set_title("Average cross-sectional factor correlations")
    _save(fig, Path(outdir) / "factor_correlations.png")
