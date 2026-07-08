# Vectorized Backtesting Engine for Systematic Trading Strategies

A lightweight Python framework to backtest rule-based trading strategies on daily
OHLC data and evaluate them with **risk-adjusted** performance metrics. Built to
study how classic technical strategies actually behave once look-ahead bias and
transaction costs are handled honestly — not to sell a magic money printer.

```
python backtester.py --tickers AAPL MSFT JPM XOM GS --cost-bps 5
```

## What it does

- Loads daily OHLCV data (live via `yfinance`, with bundled CSVs as an offline fallback).
- Implements three strategies as target-position generators:
  - **SMA Crossover** (trend-following) — long when the 20-day SMA is above the 100-day SMA.
  - **RSI Mean Reversion** (contrarian) — enter oversold (RSI < 30), exit on recovery (RSI > 50).
  - **Buy & Hold** — the benchmark every strategy must beat to justify its complexity.
- Converts positions to P&L, computes eight performance metrics, and plots equity
  curves + drawdowns per asset.

## Methodology (the parts that make a backtest trustworthy)

| Concern | How it's handled |
|---|---|
| **Look-ahead bias** | Signals are generated on bar `t` but executed on bar `t+1` (`position = signal.shift(1)`). You can't trade on a close you haven't seen. |
| **Transaction costs** | Charged on turnover (`|Δposition|`) in basis points, so churn-heavy strategies are penalised. |
| **Annualisation** | 252 trading days for volatility, Sharpe, Sortino, CAGR. |
| **Risk-free rate** | Sharpe assumes 0% (stated explicitly; trivially adjustable). |
| **Benchmark** | Every strategy is measured against buy-and-hold, not against zero. |

## Metrics reported

Total Return · CAGR · Annualised Volatility · **Sharpe** · **Sortino** ·
**Max Drawdown** · **Calmar** · Win Rate.

## Sample results (2013–2018, S&P 500 names, 5 bps costs)

| Ticker | Strategy | CAGR | Sharpe | Max Drawdown |
|---|---|---:|---:|---:|
| MSFT | Buy & Hold | 26.6% | 1.16 | −18.8% |
| MSFT | RSI Mean Reversion | 10.2% | 1.13 | **−8.8%** |
| JPM | Buy & Hold | 18.3% | 0.93 | −24.3% |
| JPM | RSI Mean Reversion | 5.7% | 0.61 | **−11.5%** |
| XOM | Buy & Hold | −2.8% | −0.07 | −34.2% |
| XOM | RSI Mean Reversion | 1.0% | 0.15 | **−12.8%** |

**Takeaway:** over a strong 2013–2018 bull market, the simple technical strategies
generally *underperform* buy-and-hold on raw return — which matches the academic
consensus that naive TA rarely survives costs. Their real value shows up on the
**downside**: they roughly halve max drawdown and cut volatility, delivering
comparable *risk-adjusted* profiles (and turning XOM's losing hold into a small
gain). The engine is the deliverable; the honest evaluation of when a strategy
does and doesn't add value is the point.

## Project structure

```
quant-backtester/
├── backtester.py        # engine: data loading, strategies, metrics, plots
├── data/                # bundled daily OHLCV CSVs (reproducible offline)
├── results/             # generated equity/drawdown charts + metrics_summary.csv
├── requirements.txt
└── README.md
```

## Extending it

Add a strategy by writing a function that takes a price DataFrame and returns a
position Series in `{-1, 0, +1}`, then register it in the `STRATEGIES` dict.
Natural next steps: parameter sweeps with walk-forward validation, position
sizing by volatility targeting, and a cointegration-based pairs-trading module.
