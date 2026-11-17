"""Two models that look at the six ETFs separately instead of only at the
portfolio return.

DCC-GARCH   a GARCH volatility for each ETF plus correlations that change
            every day (Engle's dynamic conditional correlation).
t-copula    the same GARCH volatilities, each ETF's own return distribution,
            and a t-copula for how the ETFs crash together. VaR and ES come
            from 10,000 simulated days.

Both use the same 500-day window as the other models. The GARCH models are
re-estimated every day; the DCC and copula parameters every REFIT days.
"""

import numpy as np
import pandas as pd
from scipy import optimize, stats

from models import WINDOW, fit_garch, historical

REFIT = 20  # about once a month
N_SIMS = 10_000

NAMES = ["DCC-GARCH", "t-copula"]


def univariate(window):
    """GARCH(1,1) per ETF: means, tomorrow's volatilities, past volatilities
    and standardised returns."""
    mu, sigma, vols, z = [], [], [], []
    for x in window.T:
        res, m, s, v = fit_garch(x, "normal")
        mu.append(m)
        sigma.append(s)
        vols.append(v)
        z.append(np.asarray(res.std_resid))
    return np.array(mu), np.array(sigma), np.column_stack(vols), np.column_stack(z)


# --- DCC ---

def dcc_filter(z, a, b):
    """Correlation matrices for every day in the window plus one for tomorrow."""
    n, k = z.shape
    qbar = z.T @ z / n
    outer = z[:, :, None] * z[:, None, :]
    q = np.empty((n + 1, k, k))
    q[0] = qbar
    for t in range(n):
        q[t + 1] = (1 - a - b) * qbar + a * outer[t] + b * q[t]
    d = np.sqrt(np.einsum("tii->ti", q))
    return q / (d[:, :, None] * d[:, None, :])


def dcc_loglik(params, z):
    a, b = params
    if a < 0 or b < 0 or a + b >= 0.999:
        return 1e10
    r = dcc_filter(z, a, b)[:-1]
    _, logdet = np.linalg.slogdet(r)
    x = np.linalg.solve(r, z[:, :, None])[..., 0]
    return 0.5 * np.sum(logdet + np.sum(z * x, axis=1))


def fit_dcc(z):
    res = optimize.minimize(dcc_loglik, [0.02, 0.95], args=(z,), method="Nelder-Mead")
    return res.x


def dcc_risk(window, w, mu, sigma, vols, z, a, b):
    corr = dcc_filter(z, a, b)
    # portfolio volatility on each past day and tomorrow: sqrt(w' D R D w)
    past = np.einsum("ti,tij,tj->t", w * vols, corr[:-1], w * vols)
    tomorrow = (w * sigma) @ corr[-1] @ (w * sigma)
    # standardised portfolio returns keep the real tail shape, as in filtered HS
    port_mu = w @ mu
    port = np.log1p(np.expm1(window) @ w)
    zp = (port - port_mu) / np.sqrt(past)
    return historical(port_mu + np.sqrt(tomorrow) * zp), corr[-1]


# --- t-copula ---

def nearest_corr(c):
    vals, vecs = np.linalg.eigh(c)
    c = vecs @ np.diag(np.clip(vals, 1e-6, None)) @ vecs.T
    d = np.sqrt(np.diag(c))
    return c / np.outer(d, d)


def fit_t_copula(z):
    n, k = z.shape
    u = (stats.rankdata(z, axis=0)) / (n + 1)

    # correlations from Kendall's tau, which is robust to the fat tails
    rho = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            tau = stats.kendalltau(z[:, i], z[:, j]).statistic
            rho[i, j] = rho[j, i] = np.sin(np.pi * tau / 2)
    rho = nearest_corr(rho)

    def neg_loglik(df):
        x = stats.t.ppf(u, df)
        return -(stats.multivariate_t.logpdf(x, shape=rho, df=df).sum()
                 - stats.t.logpdf(x, df).sum())

    df = optimize.minimize_scalar(neg_loglik, bounds=(2.1, 50), method="bounded").x
    return rho, df


def copula_risk(w, mu, sigma, z, rho, df, rng):
    x = stats.multivariate_t.rvs(shape=rho, df=df, size=N_SIMS, random_state=rng)
    u = stats.t.cdf(x, df)
    # each ETF keeps its own distribution: the empirical one of its
    # standardised returns, scaled to tomorrow's volatility
    sims = np.column_stack([np.quantile(z[:, i], u[:, i]) for i in range(len(w))])
    r = mu + sigma * sims
    port = np.log1p(np.expm1(r) @ w)
    return historical(port)


def forecast(assets, weights):
    """Rolling forecasts of both models. assets holds the daily log returns
    of the ETFs, in the same order as weights."""
    values = assets.to_numpy()
    w = weights.to_numpy()
    rng = np.random.default_rng(1)
    dcc_rows, cop_rows, corr_rows = [], [], []

    for t in range(WINDOW, len(values)):
        window = values[t - WINDOW:t]
        mu, sigma, vols, z = univariate(window)
        if (t - WINDOW) % REFIT == 0:
            a, b = fit_dcc(z)
            rho, df = fit_t_copula(z)

        risk, corr = dcc_risk(window, w, mu, sigma, vols, z, a, b)
        date = assets.index[t]
        dcc_rows.append((date, *risk))
        cop_rows.append((date, *copula_risk(w, mu, sigma, z, rho, df, rng)))
        corr_rows.append(corr[np.triu_indices(len(w), 1)])

    cols = ["date", "var99", "var975", "es975"]
    pairs = [f"{assets.columns[i]}-{assets.columns[j]}"
             for i, j in zip(*np.triu_indices(len(w), 1))]
    corr = pd.DataFrame(corr_rows, index=assets.index[WINDOW:], columns=pairs)
    return {
        "DCC-GARCH": pd.DataFrame(dcc_rows, columns=cols),
        "t-copula": pd.DataFrame(cop_rows, columns=cols),
    }, corr
