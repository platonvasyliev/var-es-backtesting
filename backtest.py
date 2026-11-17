"""Backtests for the VaR and ES forecasts in results/forecasts.csv.

    python backtest.py

A breach (or hit) is a day where the loss was larger than the 99% VaR.
Results go to results/backtest.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy

RESULTS = Path(__file__).resolve().parent / "results"


def kupiec(hits, p=0.01):
    """Is the share of breaches equal to p? Returns the p-value."""
    n, x = len(hits), hits.sum()
    rate = x / n
    lr = -2 * (xlogy(n - x, 1 - p) + xlogy(x, p) - xlogy(n - x, 1 - rate) - xlogy(x, rate))
    return stats.chi2.sf(lr, 1)


def christoffersen(hits):
    """Are breaches independent, or does one breach make the next more likely?"""
    prev, curr = hits[:-1], hits[1:]
    n00 = np.sum(~prev & ~curr)
    n01 = np.sum(~prev & curr)
    n10 = np.sum(prev & ~curr)
    n11 = np.sum(prev & curr)

    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    pi0 = n01 / (n00 + n01)
    pi1 = n11 / (n10 + n11) if n10 + n11 else 0.0

    restricted = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    free = xlogy(n00, 1 - pi0) + xlogy(n01, pi0) + xlogy(n10, 1 - pi1) + xlogy(n11, pi1)
    return stats.chi2.sf(-2 * (restricted - free), 1)


def traffic_light(hits, window=250):
    """Basel zones over every 250-day window: green 0-4, yellow 5-9, red 10+."""
    counts = pd.Series(hits).rolling(window).sum().dropna()
    return {
        "yellow %": 100 * ((counts >= 5) & (counts < 10)).mean(),
        "red %": 100 * (counts >= 10).mean(),
        "max breaches per 250d": int(counts.max()),
    }


def es_test(loss, var975, es975, n_boot=10_000, seed=1):
    """McNeil-Frey: on days beyond the 97.5% VaR, the loss minus the ES should
    average zero. Bootstrap p-value against the ES being too low."""
    excess = (loss - es975)[loss > var975]
    if len(excess) < 2:
        return np.nan
    rng = np.random.default_rng(seed)
    centred = excess - excess.mean()
    boot = rng.choice(centred, size=(n_boot, len(centred))).mean(axis=1)
    return (boot >= excess.mean()).mean()


def evaluate(f):
    loss = -f["return"].to_numpy()
    hits = loss > f["var99"].to_numpy()
    row = {
        "days": len(f),
        "breaches": int(hits.sum()),
        "expected": round(0.01 * len(f), 1),
        "Kupiec p": kupiec(hits),
        "Christoffersen p": christoffersen(hits),
    }
    row.update(traffic_light(hits))
    row["ES test p"] = es_test(loss, f["var975"].to_numpy(), f["es975"].to_numpy())
    row["avg VaR 99%"] = f["var99"].mean()
    return row


def main():
    f = pd.read_csv(RESULTS / "forecasts.csv", parse_dates=["date"])
    order = list(dict.fromkeys(f["model"]))
    table = pd.DataFrame({m: evaluate(g) for m, g in f.groupby("model", sort=False)}).T
    table = table.loc[order]
    table.to_csv(RESULTS / "backtest.csv", float_format="%.4f")
    with pd.option_context("display.width", 250, "display.max_columns", None,
                           "display.float_format", "{:.3f}".format):
        print(table)


if __name__ == "__main__":
    main()
