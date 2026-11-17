"""Rolling one-day VaR and ES forecasts for the portfolio.

    python run.py                 # all models
    python run.py EWMA Normal     # only these, the others in the file are kept

Each forecast uses only the WINDOW days before the forecast date. Results go
to results/forecasts.csv, one row per model and day.
"""

import sys
import time
from pathlib import Path

import pandas as pd

from data import load_prices, returns
from models import MODELS, WINDOW

OUT = Path(__file__).resolve().parent / "results" / "forecasts.csv"


def forecast(r, model):
    rows = []
    values = r.to_numpy()
    for t in range(WINDOW, len(r)):
        var99, var975, es975 = model(values[t - WINDOW:t])
        rows.append((r.index[t], values[t], var99, var975, es975))
    return pd.DataFrame(rows, columns=["date", "return", "var99", "var975", "es975"])


def main():
    names = sys.argv[1:] or list(MODELS)
    unknown = set(names) - set(MODELS)
    if unknown:
        raise SystemExit(f"Unknown model(s): {', '.join(unknown)}")

    r = returns(load_prices())["Portfolio"]
    new = []
    for name in names:
        start = time.time()
        f = forecast(r, MODELS[name])
        f.insert(1, "model", name)
        new.append(f)
        print(f"{name}: {len(f)} days in {time.time() - start:.0f}s")

    out = pd.concat(new)
    if OUT.exists():
        old = pd.read_csv(OUT, parse_dates=["date"])
        out = pd.concat([old[~old["model"].isin(names)], out])
    # keep the models in the order of MODELS
    out["model"] = pd.Categorical(out["model"], [m for m in MODELS if m in set(out["model"])])
    out = out.sort_values(["model", "date"])
    OUT.parent.mkdir(exist_ok=True)
    out.to_csv(OUT, index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
