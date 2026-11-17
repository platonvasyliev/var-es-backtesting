"""Rolling one-day VaR and ES forecasts for the portfolio.

    python run.py                 # all models
    python run.py EWMA Normal     # only these, the others in the file are kept

Each forecast uses only the WINDOW days before the forecast date. Results go
to results/forecasts.csv, one row per model and day. The DCC correlations go
to results/dcc_correlations.csv.
"""

import sys
import time
from pathlib import Path

import pandas as pd

import multivariate
from data import WEIGHTS, load_prices, returns
from models import MODELS, WINDOW

RESULTS = Path(__file__).resolve().parent / "results"
OUT = RESULTS / "forecasts.csv"
ALL = list(MODELS) + multivariate.NAMES


def forecast(r, model):
    rows = []
    values = r.to_numpy()
    for t in range(WINDOW, len(r)):
        var99, var975, es975 = model(values[t - WINDOW:t])
        rows.append((r.index[t], var99, var975, es975))
    return pd.DataFrame(rows, columns=["date", "var99", "var975", "es975"])


def main():
    names = sys.argv[1:] or ALL
    unknown = set(names) - set(ALL)
    if unknown:
        raise SystemExit(f"Unknown model(s): {', '.join(unknown)}")

    r = returns(load_prices())
    port = r["Portfolio"]
    results = {}
    for name in [n for n in names if n in MODELS]:
        start = time.time()
        results[name] = forecast(port, MODELS[name])
        print(f"{name}: {time.time() - start:.0f}s")

    if any(n in multivariate.NAMES for n in names):
        # both multivariate models share the GARCH fits, so they run together
        start = time.time()
        multi, corr = multivariate.forecast(r[list(WEIGHTS.index)], WEIGHTS)
        results.update(multi)
        names = list(dict.fromkeys(names + multivariate.NAMES))
        corr.to_csv(RESULTS / "dcc_correlations.csv", float_format="%.4f")
        print(f"DCC-GARCH and t-copula: {time.time() - start:.0f}s")

    new = []
    for name, f in results.items():
        f.insert(1, "model", name)
        f.insert(2, "return", port.loc[f["date"]].to_numpy())
        new.append(f)
    out = pd.concat(new)
    if OUT.exists():
        old = pd.read_csv(OUT, parse_dates=["date"])
        out = pd.concat([old[~old["model"].isin(names)], out])
    out["model"] = pd.Categorical(out["model"], [m for m in ALL if m in set(out["model"])])
    out = out.sort_values(["model", "date"])
    RESULTS.mkdir(exist_ok=True)
    out.to_csv(OUT, index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
