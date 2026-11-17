"""Download the ETF prices and build the daily portfolio returns.

    python data.py            # uses data/prices.csv if it is already there
    python data.py --refresh  # download everything again

Prices come from Yahoo Finance and are adjusted for dividends and splits, so
the returns are total returns. The portfolio holds the six ETFs in equal
weights and is rebalanced every day.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent
PRICES = ROOT / "data" / "prices.csv"

TICKERS = {
    "SPY": "US equities",
    "EFA": "Developed ex-US equities",
    "EEM": "Emerging market equities",
    "IEF": "US Treasuries 7-10y",
    "LQD": "US corporate bonds",
    "VNQ": "US real estate (REITs)",
}
WEIGHTS = pd.Series(1 / len(TICKERS), index=list(TICKERS))

START = "2004-09-29"  # first trading day of VNQ
END = "2026-10-31"


def download():
    # yfinance treats the end date as exclusive
    end = (pd.Timestamp(END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    data = yf.download(list(TICKERS), start=START, end=end, auto_adjust=True, progress=False)
    prices = data["Close"][list(TICKERS)]
    if prices.empty:
        raise SystemExit("Yahoo returned no data, try again later")
    PRICES.parent.mkdir(exist_ok=True)
    prices.to_csv(PRICES, float_format="%.6f")
    return prices


def load_prices(refresh=False):
    if refresh or not PRICES.exists():
        return download()
    return pd.read_csv(PRICES, index_col=0, parse_dates=True)


def check(prices):
    """Print anything in the price data that needs a closer look."""
    print(f"{len(prices)} trading days, {prices.index[0].date()} to {prices.index[-1].date()}")

    missing = prices.isna().sum()
    if missing.any():
        print("\nMissing prices:")
        print(missing[missing > 0].to_string())

    gaps = prices.index.to_series().diff().dt.days
    long_gaps = gaps[gaps > 4]
    if len(long_gaps):
        print("\nGaps of more than 4 calendar days:")
        print(long_gaps.to_string())

    # moves this large are either a real crash day or a data error
    r = np.log(prices).diff().stack()
    big = r[r.abs() > 0.10]
    print(f"\nDaily moves above 10%: {len(big)}")
    if len(big):
        print(big.round(4).to_string())


def returns(prices):
    """Daily log returns of the ETFs and of the portfolio."""
    simple = prices.pct_change().dropna()
    port = np.log1p(simple @ WEIGHTS)
    r = np.log1p(simple)
    r["Portfolio"] = port
    return r


def summary(r):
    stats = pd.DataFrame({
        "ann. return": r.mean() * 252,
        "ann. vol": r.std() * np.sqrt(252),
        "skew": r.skew(),
        "kurtosis": r.kurt() + 3,
        "worst day": r.min(),
        "best day": r.max(),
    })
    return stats.round(3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    prices = load_prices(args.refresh)
    check(prices)
    r = returns(prices)
    print("\nDaily log returns")
    print(summary(r).to_string())
    print("\nCorrelations")
    print(r.drop(columns="Portfolio").corr().round(2).to_string())


if __name__ == "__main__":
    main()
