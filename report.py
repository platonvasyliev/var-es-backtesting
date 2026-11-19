"""Stress-period tables, stressed VaR and the charts for the README.

    python report.py

Reads results/forecasts.csv and results/dcc_correlations.csv (made by run.py)
and writes the tables and charts to results/.
"""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

from data import load_prices, returns
from models import historical

RESULTS = Path(__file__).resolve().parent / "results"

PERIODS = {
    "2008 crisis": ("2008-09-01", "2009-03-31"),
    "Euro crisis 2011": ("2011-08-01", "2011-10-31"),
    "Covid crash 2020": ("2020-02-20", "2020-04-30"),
    "Rates shock 2022": ("2022-01-01", "2022-12-31"),
    "Tariff shock 2025": ("2025-04-01", "2025-04-30"),
    "Rally 2023-26": ("2023-01-01", "2026-10-31"),
}

# 250-day stress windows for stressed VaR, as in Basel 2.5
STRESS_WINDOWS = {"2008": "2008-09-01", "2020": "2020-02-03", "2022": "2022-01-03"}

# each model keeps its colour in every chart
COLOURS = {"Skewed t": "#2a78d6", "EWMA": "#eb6834", "Filtered HS": "#1baf7a"}
BLUE = COLOURS["Skewed t"]
GREY, INK, MUTED, GRID = "#c9c8c2", "#0b0b0b", "#52514e", "#e6e5e0"


def load():
    f = pd.read_csv(RESULTS / "forecasts.csv", parse_dates=["date"])
    f["breach"] = -f["return"] > f["var99"]
    return f


def breaches_by_period(f):
    rows = {}
    for name, (start, end) in PERIODS.items():
        p = f[f["date"].between(start, end)]
        counts = p.groupby("model", sort=False, observed=True)["breach"].sum().astype(float)
        counts["Expected"] = round(0.01 * p["date"].nunique(), 1)
        rows[name] = counts
    return pd.DataFrame(rows)


def stressed_var(port):
    rows = {}
    for name, start in STRESS_WINDOWS.items():
        window = port.loc[start:].iloc[:250].to_numpy()
        var99, _, es975 = historical(window)
        rows[f"Stressed {name}"] = {"VaR 99%": var99, "ES 97.5%": es975}
    return pd.DataFrame(rows).T


def recent_levels(f):
    """Average 99% VaR per model: full sample against the 2023-26 rally."""
    full = f.groupby("model", sort=False, observed=True)["var99"].mean()
    rally = f[f["date"] >= "2023-01-01"].groupby("model", sort=False, observed=True)["var99"].mean()
    last = f[f["date"] == f["date"].max()].set_index("model")["var99"]
    return pd.DataFrame({"full sample": full, "2023-26": rally, "last day": last})


# --- charts ---

def style(ax, title):
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=12)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def pct(ax):
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))


def var_chart(f, start, end, models, title, path, extra_lines=None):
    p = f[f["date"].between(start, end)]
    ret = p.drop_duplicates("date").set_index("date")["return"]

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(ret.index, ret, width=1.5, color=GREY, label="Daily portfolio return")
    for model in models:
        m = p[p["model"] == model].set_index("date")
        label = f"{model} VaR ({int(m['breach'].sum())} breaches)"
        ax.plot(m.index, -m["var99"], color=COLOURS[model], linewidth=1.6, label=label)
    for name, level in (extra_lines or {}).items():
        ax.axhline(-level, color=MUTED, linewidth=1, linestyle="--")
        ax.text(ret.index[len(ret) // 2], -level - 0.001, f"{name} VaR {level:.1%}",
                ha="center", va="top", fontsize=8.5, color=MUTED)
    style(ax, title)
    pct(ax)
    if extra_lines:
        ax.set_ylim(-0.075, 0.07)
        ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=3)
    else:
        ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def correlation_chart(path):
    c = pd.read_csv(RESULTS / "dcc_correlations.csv", index_col=0, parse_dates=True)["SPY-IEF"]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axvspan(pd.Timestamp("2022-01-01"), pd.Timestamp("2022-12-31"), color=GRID, alpha=0.6)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.plot(c.index, c, color=BLUE, linewidth=1.4)
    ax.text(pd.Timestamp("2022-07-01"), 0.55, "2022", ha="center", fontsize=9, color=MUTED)
    style(ax, "Correlation between US stocks (SPY) and Treasuries (IEF), DCC-GARCH")
    ax.set_ylim(-0.9, 0.7)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def heatmap(table, path):
    expected = table.loc["Expected"]
    counts = table.drop(index="Expected")
    ratio = counts / expected

    fig, ax = plt.subplots(figsize=(10, 4.6))
    # log scale: 1x expected is light, 20x expected is darkest
    norm = LogNorm(vmin=0.5, vmax=20)
    ax.imshow(ratio.clip(lower=0.5).to_numpy(dtype=float), cmap="Blues", norm=norm, aspect="auto")
    for i in range(counts.shape[0]):
        for j in range(counts.shape[1]):
            r = ratio.iat[i, j]
            ax.text(j, i, int(counts.iat[i, j]), ha="center", va="center", fontsize=9,
                    color="white" if r > 5 else INK)
    ax.set_xticks(range(counts.shape[1]),
                  [f"{c}\n(expected {e:g})" for c, e in zip(counts.columns, expected)],
                  fontsize=8.5, color=MUTED)
    ax.set_yticks(range(counts.shape[0]), counts.index, fontsize=9, color=INK)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title("VaR breaches per stress period (darker = more breaches than expected)",
                 loc="left", fontsize=12, color=INK, pad=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    f = load()
    port = returns(load_prices())["Portfolio"]

    table = breaches_by_period(f)
    svar = stressed_var(port)
    levels = recent_levels(f)
    table.to_csv(RESULTS / "breaches_by_period.csv")
    svar.to_csv(RESULTS / "stressed_var.csv", float_format="%.4f")
    levels.to_csv(RESULTS / "var_levels.csv", float_format="%.4f")

    with pd.option_context("display.width", 200, "display.max_columns", None):
        print("Breaches per period\n", table, "\n")
        print("Stressed VaR (today's weights, 250-day stress window)\n", svar.round(4), "\n")
        print("Average 99% VaR\n", levels.round(4))

    var_chart(f, "2007-07-01", "2009-12-31", ["Skewed t", "EWMA", "Filtered HS"],
              "2007-2009: daily returns and 99% VaR", RESULTS / "crisis_2008.png")
    var_chart(f, "2023-01-01", "2026-10-31", ["Skewed t", "Filtered HS"],
              "2023-2026: VaR in the rally against stressed VaR", RESULTS / "rally_2023_26.png",
              extra_lines=svar["VaR 99%"].to_dict())
    correlation_chart(RESULTS / "stock_bond_correlation.png")
    heatmap(table, RESULTS / "breaches_by_period.png")


if __name__ == "__main__":
    main()
