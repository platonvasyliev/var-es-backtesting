"""One-day VaR and ES models for a single return series.

Every model takes the last WINDOW daily returns and returns three numbers for
the next day, all as positive losses:

    var99   99% Value-at-Risk
    var975  97.5% Value-at-Risk (needed for the ES backtest)
    es975   97.5% Expected Shortfall
"""

import numpy as np
from arch import arch_model
from arch.univariate import SkewStudent
from scipy import stats

WINDOW = 500


def historical(r):
    var99 = -np.quantile(r, 0.01)
    var975 = -np.quantile(r, 0.025)
    es975 = -r[r <= -var975].mean()
    return var99, var975, es975


def normal_risk(mu, sigma):
    z99, z975 = stats.norm.ppf([0.01, 0.025])
    es975 = -(mu - sigma * stats.norm.pdf(z975) / 0.025)
    return -(mu + sigma * z99), -(mu + sigma * z975), es975


def normal(r):
    return normal_risk(r.mean(), r.std(ddof=1))


def student_t(r):
    df, loc, scale = stats.t.fit(r)
    q99, q975 = stats.t.ppf([0.01, 0.025], df)
    # closed form for the tail mean of a t distribution
    tail = stats.t.pdf(q975, df) / 0.025 * (df + q975**2) / (df - 1)
    return -(loc + scale * q99), -(loc + scale * q975), -(loc - scale * tail)


def skewt_risk(mu, sigma, shape):
    dist = SkewStudent()
    q99, q975 = dist.ppf(np.array([0.01, 0.025]), shape)
    # no closed form for ES here, so average the quantiles below 2.5%
    u = 0.025 * (np.arange(1000) + 0.5) / 1000
    tail = dist.ppf(u, shape).mean()
    return -(mu + sigma * q99), -(mu + sigma * q975), -(mu + sigma * tail)


def skewed_t(r):
    # Hansen's skewed t: mean, variance, tail thickness and skewness are all
    # estimated. arch works better with returns in percent.
    res = arch_model(r * 100, mean="Constant", vol="Constant", dist="skewt").fit(disp="off")
    mu = res.params["mu"] / 100
    sigma = np.sqrt(res.params["sigma2"]) / 100
    return skewt_risk(mu, sigma, res.params[["eta", "lambda"]].to_numpy())


def fit_garch(r, dist):
    """GARCH(1,1) with a constant mean. Returns the fit, the mean, tomorrow's
    volatility and the volatility on each day of the window."""
    # arch rescales the data itself if returns are too small (bond ETFs)
    res = arch_model(r * 100, mean="Constant", vol="GARCH", p=1, q=1, dist=dist,
                     rescale=True).fit(disp="off")
    unit = 100 * res.scale
    sigma = np.sqrt(res.forecast(horizon=1, reindex=False).variance.iloc[0, 0]) / unit
    vols = np.asarray(res.conditional_volatility) / unit
    return res, res.params["mu"] / unit, sigma, vols


def garch(r):
    # same skewed t as above, but the volatility changes every day
    res, mu, sigma, _ = fit_garch(r, "skewt")
    return skewt_risk(mu, sigma, res.params[["eta", "lambda"]].to_numpy())


def filtered_hs(r):
    # GARCH fitted with normal errors only to get the volatility path. The
    # tail shape comes from the past standardised returns, rescaled to
    # tomorrow's volatility.
    res, mu, sigma, _ = fit_garch(r, "normal")
    z = np.asarray(res.std_resid)
    return historical(mu + sigma * z)


def ewma(r, lam=0.94):
    # RiskMetrics: zero mean, variance updated with a decay factor of 0.94
    var = r.var()
    for x in r:
        var = lam * var + (1 - lam) * x**2
    return normal_risk(0.0, np.sqrt(var))


MODELS = {
    "Historical simulation": historical,
    "Normal": normal,
    "Student-t": student_t,
    "Skewed t": skewed_t,
    "EWMA": ewma,
    "GARCH skewed t": garch,
    "Filtered HS": filtered_hs,
}
