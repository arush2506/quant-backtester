"""
Vectorized Backtesting Engine for Systematic Trading Strategies
================================================================

A lightweight, dependency-light framework to backtest rule-based trading
strategies on daily OHLC data and evaluate them with risk-adjusted metrics.

Design decisions (the things that make a backtest honest):
  * Signals are generated on bar t and executed on bar t+1 (position = signal.shift(1)).
    This eliminates look-ahead bias -- you cannot trade on a close you have not seen yet.
  * Returns are simple daily returns; strategy return = position(t) * asset_return(t).
  * Transaction costs are charged on turnover (|change in position|), in basis points.
  * All annualisation uses 252 trading days. Sharpe assumes a 0% risk-free rate
    (stated explicitly so it can be adjusted).

Data:
  * Primary loader tries yfinance (live, always-fresh) if installed + online.
  * Falls back to the bundled CSVs in ./data so the repo is fully reproducible offline.

Author: Arush Tiwari
"""

from __future__ import annotations
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

TRADING_DAYS = 252
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_prices(ticker: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Return a DataFrame indexed by Date with OHLCV columns.

    Tries yfinance first (fresh data); falls back to bundled CSV so results
    are always reproducible even without a network connection.
    """
    try:
        import yfinance as yf  # optional dependency
        df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
        if len(df):
            df = df.rename(columns=str.title)
            df.index.name = "Date"
            return df[["Open", "High", "Low", "Close", "Volume"]]
    except Exception:
        pass  # fall back to bundled data

    path = os.path.join(DATA_DIR, f"{ticker}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No live data and no bundled CSV for {ticker}. "
            f"Available: {[f[:-4] for f in os.listdir(DATA_DIR) if f.endswith('.csv')]}"
        )
    df = pd.read_csv(path, parse_dates=["Date"]).set_index("Date").sort_index()
    if start:
        df = df[df.index >= pd.to_datetime(start)]
    if end:
        df = df[df.index <= pd.to_datetime(end)]
    return df


# --------------------------------------------------------------------------- #
# Strategies  -> each returns a target-position Series in {-1, 0, +1}
# --------------------------------------------------------------------------- #
def sma_crossover(prices: pd.DataFrame, fast: int = 20, slow: int = 100,
                  allow_short: bool = False) -> pd.Series:
    """Trend-following. Long when fast SMA is above slow SMA.

    Economic rationale: prices trend; a rising short-term average relative to
    the long-term average is a momentum signal.
    """
    close = prices["Close"]
    sma_fast = close.rolling(fast).mean()
    sma_slow = close.rolling(slow).mean()
    pos = (sma_fast > sma_slow).astype(float)          # 1 when long, 0 when flat
    if allow_short:
        pos = np.where(sma_fast > sma_slow, 1.0, -1.0)  # flip to short instead of flat
        pos = pd.Series(pos, index=close.index)
    return pos.rename("signal")


def rsi_mean_reversion(prices: pd.DataFrame, period: int = 14,
                       oversold: int = 30, exit_level: int = 50) -> pd.Series:
    """Contrarian. Buy oversold, hold until momentum normalises.

    Economic rationale: short-term overreaction tends to revert. Enter when
    RSI < oversold, exit when RSI > exit_level, hold position in between.
    """
    close = prices["Close"]
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)

    pos = pd.Series(np.nan, index=close.index)
    pos[rsi < oversold] = 1.0   # enter long when oversold
    pos[rsi > exit_level] = 0.0  # exit when recovered
    pos = pos.ffill().fillna(0.0)  # hold in between; start flat
    return pos.rename("signal")


def buy_and_hold(prices: pd.DataFrame) -> pd.Series:
    """Benchmark: always fully invested."""
    return pd.Series(1.0, index=prices.index, name="signal")


# --------------------------------------------------------------------------- #
# Backtest core
# --------------------------------------------------------------------------- #
def run_backtest(prices: pd.DataFrame, signal: pd.Series, cost_bps: float = 5.0) -> pd.DataFrame:
    """Turn a target-position signal into a P&L series.

    cost_bps: round-trip-ish transaction cost applied to turnover, in basis
    points of notional (5 bps = 0.05%).
    """
    asset_ret = prices["Close"].pct_change().fillna(0.0)

    # KEY: act on tomorrow's bar, not today's -> no look-ahead bias.
    position = signal.shift(1).fillna(0.0)

    turnover = position.diff().abs().fillna(0.0)
    costs = turnover * (cost_bps / 1e4)

    strat_ret = position * asset_ret - costs
    equity = (1 + strat_ret).cumprod()

    out = pd.DataFrame({
        "asset_ret": asset_ret,
        "position": position,
        "strat_ret": strat_ret,
        "equity": equity,
    })
    return out


# --------------------------------------------------------------------------- #
# Performance metrics
# --------------------------------------------------------------------------- #
def performance_metrics(strat_ret: pd.Series) -> dict:
    strat_ret = strat_ret.dropna()
    equity = (1 + strat_ret).cumprod()
    n = len(strat_ret)

    total_return = equity.iloc[-1] - 1
    cagr = equity.iloc[-1] ** (TRADING_DAYS / n) - 1
    vol = strat_ret.std() * np.sqrt(TRADING_DAYS)
    sharpe = (strat_ret.mean() * TRADING_DAYS) / vol if vol > 0 else np.nan

    downside = strat_ret[strat_ret < 0].std() * np.sqrt(TRADING_DAYS)
    sortino = (strat_ret.mean() * TRADING_DAYS) / downside if downside > 0 else np.nan

    running_max = equity.cummax()
    drawdown = equity / running_max - 1
    max_dd = drawdown.min()
    calmar = cagr / abs(max_dd) if max_dd < 0 else np.nan

    active = strat_ret[strat_ret != 0]
    win_rate = (active > 0).mean() if len(active) else np.nan

    return {
        "Total Return": total_return,
        "CAGR": cagr,
        "Ann. Volatility": vol,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Max Drawdown": max_dd,
        "Calmar": calmar,
        "Win Rate": win_rate,
    }


def drawdown_series(strat_ret: pd.Series) -> pd.Series:
    equity = (1 + strat_ret).cumprod()
    return equity / equity.cummax() - 1


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
STRATEGIES = {
    "sma_crossover": sma_crossover,
    "rsi_mean_reversion": rsi_mean_reversion,
    "buy_and_hold": buy_and_hold,
}


def evaluate_ticker(ticker: str, cost_bps: float, start=None, end=None) -> tuple[pd.DataFrame, dict]:
    prices = load_prices(ticker, start, end)
    results, metrics_rows = {}, {}
    for name, fn in STRATEGIES.items():
        sig = fn(prices)
        bt = run_backtest(prices, sig, cost_bps=cost_bps)
        results[name] = bt
        m = performance_metrics(bt["strat_ret"])
        m["Ticker"] = ticker
        m["Strategy"] = name
        metrics_rows[name] = m
    return prices, {"results": results, "metrics": metrics_rows}


def plot_ticker(ticker: str, results: dict, outdir: str):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                    gridspec_kw={"height_ratios": [3, 1]})
    colors = {"sma_crossover": "#1f77b4", "rsi_mean_reversion": "#2ca02c",
              "buy_and_hold": "#7f7f7f"}
    for name, bt in results.items():
        ax1.plot(bt.index, bt["equity"], label=name.replace("_", " ").title(),
                 color=colors.get(name), lw=1.6,
                 ls="--" if name == "buy_and_hold" else "-")
        if name != "buy_and_hold":
            dd = drawdown_series(bt["strat_ret"])
            ax2.fill_between(dd.index, dd.values, 0, color=colors.get(name), alpha=0.35)

    ax1.set_title(f"{ticker} — Strategy Equity Curves (growth of $1, net of {5} bps costs)")
    ax1.set_ylabel("Equity ($1 start)")
    ax1.legend(loc="upper left", frameon=False)
    ax1.grid(alpha=0.25)
    ax2.set_title("Drawdown")
    ax2.set_ylabel("Drawdown")
    ax2.grid(alpha=0.25)
    plt.tight_layout()
    path = os.path.join(outdir, f"{ticker}_equity.png")
    plt.savefig(path, dpi=130)
    plt.close()
    return path


def main():
    ap = argparse.ArgumentParser(description="Vectorized systematic-strategy backtester")
    ap.add_argument("--tickers", nargs="+",
                    default=["AAPL", "MSFT", "JPM", "XOM", "GS"])
    ap.add_argument("--cost-bps", type=float, default=5.0)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    all_metrics = []

    for t in args.tickers:
        prices, out = evaluate_ticker(t, args.cost_bps, args.start, args.end)
        plot_ticker(t, out["results"], RESULTS_DIR)
        for m in out["metrics"].values():
            all_metrics.append(m)

    metrics_df = pd.DataFrame(all_metrics)
    cols = ["Ticker", "Strategy", "Total Return", "CAGR", "Ann. Volatility",
            "Sharpe", "Sortino", "Max Drawdown", "Calmar", "Win Rate"]
    metrics_df = metrics_df[cols].sort_values(["Ticker", "Strategy"])

    # Pretty print
    show = metrics_df.copy()
    for c in ["Total Return", "CAGR", "Ann. Volatility", "Max Drawdown", "Win Rate"]:
        show[c] = (show[c] * 100).round(1).astype(str) + "%"
    for c in ["Sharpe", "Sortino", "Calmar"]:
        show[c] = show[c].round(2)
    print("\n" + "=" * 100)
    print("BACKTEST RESULTS  (daily data, signals lagged 1 bar, "
          f"{args.cost_bps:.0f} bps costs on turnover)")
    print("=" * 100)
    print(show.to_string(index=False))

    metrics_df.to_csv(os.path.join(RESULTS_DIR, "metrics_summary.csv"), index=False)
    print(f"\nSaved metrics -> results/metrics_summary.csv")
    print(f"Saved charts  -> results/*_equity.png")


if __name__ == "__main__":
    main()
