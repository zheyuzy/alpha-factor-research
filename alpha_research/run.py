from __future__ import annotations

import logging
from pathlib import Path

from .backtest import backtest_all
from .config import DEFAULT_CONFIG, Config
from .data import download_prices, fetch_fundamentals_yfinance, load_fundamentals_csv
from .factors import build_factors
from .metrics import factor_correlations, summary_table
from .plotting import plot_cumulative, plot_factor_correlations, plot_ic, plot_turnover

log = logging.getLogger(__name__)


def main(cfg: Config = DEFAULT_CONFIG):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    prices = download_prices(cfg.tickers, cfg.start, cfg.end)
    fundamentals = None
    if cfg.fundamentals_csv and Path(cfg.fundamentals_csv).exists():
        fundamentals = load_fundamentals_csv(cfg.fundamentals_csv)
    else:
        log.info("No fundamentals CSV; trying yfinance statements (point-in-time caveats apply)")
        fundamentals = fetch_fundamentals_yfinance(cfg.tickers, cfg.filing_lag_days)
    factors = build_factors(prices, fundamentals, cfg.filing_lag_days)
    results = backtest_all(prices, factors, n_quantiles=cfg.n_quantiles, cost_bps=cfg.cost_bps, freq=cfg.rebalance)
    table = summary_table(results)
    print(table.to_string(float_format=lambda x: f"{x:.4f}"))
    corr = factor_correlations(factors)
    print("\nFactor correlations:\n", corr.to_string(float_format=lambda x: f"{x:.3f}"))
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(cfg.output_dir / "summary.csv")
    corr.to_csv(cfg.output_dir / "factor_correlations.csv")
    plot_cumulative(results, cfg.output_dir)
    plot_ic(results, cfg.output_dir)
    plot_turnover(results, cfg.output_dir)
    plot_factor_correlations(corr, cfg.output_dir)
    print(f"Plots and tables written to {cfg.output_dir}")


if __name__ == "__main__":
    main()
