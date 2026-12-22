# VaR and ES backtesting on a diversified ETF portfolio

Nine models forecast the one-day 99% Value-at-Risk and 97.5% Expected Shortfall of an
equal-weight portfolio of six ETFs every trading day from September 2006 to October 2026
(5,057 days). Each forecast is then checked against what actually happened, with the
backtests a bank's model validation team would use.

The question: which models hold up, in which crises do they fail, and what do they say
about risk after the calm rally of 2023-2026?

**In short:** filtered historical simulation is the only model that passes every test.
Letting volatility change over time matters more than the shape of the tails, and the most
complex models do not do better. Measured risk is low today (99% VaR of 1.4%), but a repeat
of 2008 would take it to 6.7%.

**[Read the report (PDF, 6 pages)](VaR_ES_Backtesting_Report.pdf)** for the full write-up.
This page has the same results plus how to run the code.

## Portfolio and data

| ETF | Asset class | Weight |
|---|---|---|
| SPY | US equities | 1/6 |
| EFA | Developed ex-US equities | 1/6 |
| EEM | Emerging market equities | 1/6 |
| IEF | US Treasuries 7-10y | 1/6 |
| LQD | US corporate bonds | 1/6 |
| VNQ | US real estate (REITs) | 1/6 |

- Daily prices from Yahoo Finance (`yfinance`), adjusted for dividends and splits, so
  returns are total returns in USD.
- 29 September 2004 (first trading day of VNQ) to 30 October 2026. US-listed ETFs because
  European ones mostly start after 2009 and would miss 2008.
- Equal weights, rebalanced daily, so the weights carry no view of my own. Equal money is
  not equal risk: stocks and REITs drive most of the portfolio's VaR.
- No missing prices. The 45 daily moves above 10% are all real (autumn 2008 to spring 2009,
  March 2020). The portfolio's daily returns have a kurtosis of 20, against 3 for a normal
  distribution.

## How the test works

The project only tests forecasts: nothing is traded on them and the weights stay equal. For
each model, every trading day:

1. Take the last 500 daily returns.
2. Estimate the distribution of tomorrow's return and read off the 99% VaR, the loss that
   should be exceeded on 1 day in 100.
3. Compare it with what the portfolio really returned the next day. A larger loss than the
   VaR is a breach.
4. Move the window one day forward and repeat, 5,057 times.

Example: for 3 April 2025 Filtered HS forecast a VaR of 1.4% and the portfolio lost 1.9%, a
breach. For 30 October 2026 the VaR was also 1.4% and the loss 0.8%, no breach.

The true distribution of tomorrow's return cannot be observed, so counting breaches is how
a model is judged. A good model has the right number, not the fewest: too many means it
understates risk, too few means it asks for more capital than needed. Breaches should also
be spread out, not bunched together in a crisis.

## Models

Every model uses only the 500 trading days before the forecast date. They answer two
questions: what shape do the tails have, and does volatility change over time?

| # | Model | Tails | Volatility |
|---|---|---|---|
| 1 | Historical simulation | Empirical | Fixed within the window |
| 2 | Normal | Normal | Fixed within the window |
| 3 | Student-t | Fat | Fixed within the window |
| 4 | Skewed t (Hansen) | Fat and skewed | Fixed within the window |
| 5 | EWMA (RiskMetrics, lambda = 0.94) | Normal | Changes daily |
| 6 | GARCH(1,1), skewed t errors | Fat and skewed | GARCH |
| 7 | Filtered historical simulation | Empirical | GARCH |
| 8 | DCC-GARCH | Empirical, per portfolio | GARCH per ETF, correlations change daily |
| 9 | t-copula Monte Carlo | Empirical, per ETF | GARCH per ETF, t-copula for joint crashes |

- Models 4 and 6 have the same tail shape, so the difference between them is only the
  volatility model.
- Filtered HS fits GARCH with normal errors only to get the volatility path. Past returns
  are divided by their GARCH volatility and rescaled to tomorrow's.
- DCC-GARCH: a GARCH per ETF plus Engle's dynamic conditional correlation, written by hand
  (`multivariate.py`). Portfolio VaR comes from the standardised portfolio returns scaled to
  tomorrow's portfolio volatility.
- t-copula: correlations from Kendall's tau, degrees of freedom by maximum likelihood, 10,000
  simulated days. Each ETF keeps the empirical distribution of its standardised returns.
- GARCH models are re-estimated every day, the DCC and copula parameters every 20 days.

## Backtests

A breach is a day where the loss was larger than the 99% VaR. Over 5,057 days about 51
are expected.

- **Kupiec:** is the share of breaches 1%?
- **Christoffersen:** are breaches independent, or does one breach make the next more likely?
- **Basel traffic light:** breaches in every 250-day window. Green 0-4, yellow 5-9, red 10+.
- **ES test (McNeil-Frey):** on days beyond the 97.5% VaR, the loss minus the ES should
  average zero. Bootstrap p-value, one-sided against the ES being too low.

On simulated data with a correct model, Kupiec rejects 4.8% of the time at the 5% level and
Christoffersen 1.6%, so the Christoffersen test is somewhat conservative with this few breaches.

## Results

| Model | Breaches | Kupiec p | Christoffersen p | Red zone | Max per 250 days | ES test p | Avg VaR |
|---|---|---|---|---|---|---|---|
| Historical simulation | 78 | 0.000 | 0.001 | 11.5% | 21 | 0.021 | 2.4% |
| Normal | 122 | 0.000 | 0.000 | 22.2% | 32 | 0.000 | 2.0% |
| Student-t | 74 | 0.002 | 0.001 | 11.3% | 19 | 0.295 | 2.5% |
| Skewed t | 69 | 0.014 | 0.000 | 7.4% | 18 | 0.396 | 2.5% |
| EWMA | 110 | 0.000 | 0.044 | 4.9% | 13 | 0.000 | 1.8% |
| GARCH skewed t | 70 | 0.009 | 0.003 | 0% | 8 | 0.049 | 2.0% |
| **Filtered HS** | **63** | **0.091** | **0.244** | **0%** | **8** | **0.146** | **2.1%** |
| DCC-GARCH | 66 | 0.037 | 0.012 | 0% | 7 | 0.062 | 2.0% |
| t-copula | 69 | 0.014 | 0.017 | 0% | 7 | 0.031 | 1.9% |

Red zone = share of 250-day windows with 10 or more breaches. A p-value below 0.05 means
the model fails that test. A model passes the traffic light if it is never in the red zone;
Filtered HS was in the yellow zone 19% of the time.

1. **Filtered HS is the only model that passes every test**, and it needs less capital on
   average (2.1%) than the fat-tailed static models (2.5%).
2. **Normal tails fail badly:** 122 breaches instead of 51.
3. **Fat tails fix the level, not the timing.** Student-t and skewed t pass the ES test
   but their breaches cluster: 16 and 17 in the 2008 crisis alone.
4. **Volatility that changes over time matters most.** Every GARCH-based model stays out
   of the red zone. Skewed t against GARCH skewed t (same tails): red zone from 7.4% to 0%,
   worst 250-day window from 18 breaches to 8.
5. **More complex is not better.** DCC-GARCH and the t-copula come close but do not beat
   Filtered HS. A likely reason is that more parameters bring more estimation error.

![VaR in 2007-2009](results/crisis_2008.png)

## Stress periods

| Period | Expected | Skewed t | EWMA | Filtered HS | DCC-GARCH | t-copula |
|---|---|---|---|---|---|---|
| 2008 crisis (Sep 2008 - Mar 2009) | 1.5 | 16 | 6 | 6 | 5 | 5 |
| Euro crisis (Aug - Oct 2011) | 0.7 | 3 | 3 | 2 | 2 | 2 |
| Covid crash (20 Feb - 30 Apr 2020) | 0.5 | 8 | 6 | 3 | 4 | 4 |
| Rates shock (2022) | 2.5 | 5 | 6 | 3 | 3 | 6 |
| Tariff shock (April 2025) | 0.2 | 4 | 2 | 2 | 2 | 2 |
| Rally (2023 - Oct 2026) | 9.6 | 8 | 14 | 12 | 12 | 13 |

All models are breached in sudden crashes. None sees a crash coming; the GARCH-based ones
adjust within days, the static ones take months.

![Breaches per stress period](results/breaches_by_period.png)

**2022.** Stocks and Treasuries fell together. Their DCC correlation averaged -0.38 from
2007 to 2021 and has been positive on 72% of days since 2022, so the portfolio is less
diversified now than its history suggests. The t-copula had 6 breaches in 2022 against 3 for
DCC-GARCH. One likely reason is that its correlations are averaged over two years, so they
react slowly: in the second half of 2022 it still used -0.04 on average for stocks against
Treasuries, while DCC averaged +0.11.

![Stock-bond correlation](results/stock_bond_correlation.png)

## The 2023-2026 rally

- **Low measured risk after calm years.** The reactive models lowered their VaR during the
  rally (Filtered HS as low as 1.1%) and then had more breaches than expected (11-14
  against 9.6), while the slow static models had fewer (7-8), except the normal model (12).
  This is the procyclicality of VaR: risk looks lowest after a calm period.
- **April 2025.** After the tariff announcement every model was breached on 3 and 4 April.
  The reactive models then raised their VaR and had no further breaches; the static ones
  were breached again on 7 and 10 April.
- **Stressed VaR.** Today's portfolio replayed through a 250-day stress window (as in
  Basel 2.5):

| | 99% VaR | 97.5% ES |
|---|---|---|
| Filtered HS, 30 Oct 2026 | 1.4% | |
| Stressed, 2008 window | 6.7% | 6.6% |
| Stressed, 2020 window | 5.7% | 5.7% |
| Stressed, 2022 window | 2.5% | 2.4% |

A repeat of 2008 or 2020 would put the one-day VaR at four to five times today's level.

![VaR in the rally against stressed VaR](results/rally_2023_26.png)

VaR measures volatility, not valuation. These models cannot say whether the market is
overpriced; they show how low measured risk is today and how far it can jump.

## Running it

```
python -m venv .venv
.venv\Scripts\activate          # Windows; source .venv/bin/activate elsewhere
pip install -r requirements.txt
```

```
python data.py        # downloads prices to data/prices.csv and checks them
python run.py         # rolling forecasts, about 10 minutes
python backtest.py    # results/backtest.csv
python report.py      # stress tables and charts in results/
```

`python run.py EWMA "Filtered HS"` reruns only those models. Downloaded prices are not in
the repository; the forecasts and results are.

| File | What it does |
|---|---|
| `data.py` | Tickers, weights, download, data checks, portfolio returns |
| `models.py` | Models 1-7 |
| `multivariate.py` | DCC-GARCH and t-copula |
| `run.py` | Rolling forecasts |
| `backtest.py` | The four tests |
| `report.py` | Stress periods, stressed VaR, charts |
| `results/` | Forecasts, test results, tables and charts |
| `VaR_ES_Backtesting_Report.pdf` | The written report |

## Limitations

- One-day horizon only. Bank capital uses 10 days; scaling one-day VaR up assumes
  returns are independent, which the GARCH results contradict.
- Fixed weights rebalanced daily, no transaction costs.
- Log returns of US-listed ETFs in USD. A euro investor would also carry currency risk.
- Yahoo Finance data is free but not an official source.
- The copula's correlations are fixed for two years at a time; a dynamic copula would
  react faster in a year like 2022.
- 1 of the 40,456 GARCH fits did not converge (SPY, 8 September 2008).
