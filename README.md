# Alpha Factor Research

Momentum (12-1), value (book-to-price), and quality (gross profit / assets, EBIT / equity) factor signals on a large-cap universe, backtested as monthly long-short quintile portfolios with transaction costs.

## How it works

1. `data.py` downloads adjusted prices (Alpaca Market Data API, `adjustment=all`) and builds point-in-time fundamental panels: a statement only becomes visible at `available_date` (period end + 90 days by default), never at period end.
2. `factors.py` winsorizes and cross-sectionally z-scores each signal.
3. `portfolio.py` forms equal-weight long top-quintile / short bottom-quintile weights at each month-end; weights are shifted one day before earning returns (no same-day lookahead).
4. `backtest.py` charges `cost_bps` on one-way turnover and computes rank IC against 21-day forward returns.
5. `metrics.py` reports annualised return, Sharpe, max drawdown, turnover, mean IC and IC-IR, plus average factor correlations.
6. `run.py` writes `summary.csv`, `factor_correlations.csv`, and four PNG plots to `output/`.

## Usage

```sh
pip install -r requirements.txt
python -m alpha_research.run
pytest -v
```

Fundamentals come from `examples/fundamentals.csv` if present (columns: ticker, period_end, available_date, total_assets, total_equity, total_debt, gross_profit, ebit, net_income); Alpaca has no fundamentals endpoint, so without the CSV the value/quality factors stay empty.

## Caveats

CSV fundamentals are current vintages, not as-first-reported, so restatements leak; the default universe is today's large caps (survivorship bias); value uses book equity / price without shares outstanding unless a shares panel is supplied.

## Sources

Jegadeesh & Titman (1993); Fama & French (1993); Novy-Marx (2013); Asness et al. (2019) Quality Minus Junk; Alpaca Market Data API docs.

## Backtest validation

Most factor repos report a raw Sharpe. This one stress-tests it (`alpha_research/validation.py`):

- **Purged K-fold with embargo** (López de Prado, AFML Ch. 7) so overlapping labels cannot leak between train and test.
- **Deflated Sharpe Ratio** (Bailey & López de Prado, 2014) — adjusts the Sharpe for the number of trials run and non-normal returns.
- **Probability of Backtest Overfitting** via CSCV (Bailey et al.) — how often the in-sample winner ranks below median out-of-sample.
- **IC decay** — information coefficient at horizons 1/5/10/20 with the signal's half-life, which sets the rebalance frequency.

Headline claim format: "After N trials, purged OOS and DSR/PBO correction, the effect remains X."

## BTC sidekick (Deribit)

`btc_sidekick/factors.py` builds BTC time-series factors from Deribit perp OHLCV and DVOL: 30-day momentum, trend vs 50-day mean, realized-vol regime, and the volatility risk premium (DVOL² − realized variance). Each factor is evaluated the same way as the equity factors — Spearman IC, net-of-cost Sharpe, Deflated Sharpe, and purged out-of-sample Sharpe — so BTC claims get no free pass.
