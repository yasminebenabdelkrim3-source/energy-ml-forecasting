# Machine Learning on Energy Market Data

[![CI](https://github.com/yasminebenabdelkrim3-source/energy-ml-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/yasminebenabdelkrim3-source/energy-ml-forecasting/actions/workflows/ci.yml)

**Where does machine learning actually help on energy prices, and where does it not?**

Three tasks on daily Brent crude and Henry Hub natural gas prices (EIA) with the VIX (CBOE),
1997-2026, all evaluated strictly out of sample (models refitted every January on past data only, with a gap
so that no training target overlaps the test year):

1. **Time-series forecasting**: realised volatility over the next 5 days. Benchmark HAR model vs ridge, gradient boosting and an LSTM.
2. **Classification**: will the price be up or down in 5 days?
3. **Anomaly detection**: flag abnormal market days with an Isolation Forest, checked against documented stress episodes.

## Headline results

From `python -m scripts.run_all`, test years 2008-2026; full output in [`results/summary.json`](results/summary.json).

### 1. Volatility forecasting: a small, real gain from boosting on top of HAR

Error on log volatility; R² out of sample relative to HAR (positive = better than HAR); Diebold-Mariano test
against HAR (negative = better, Newey-West variance).

| Model | Brent RMSE | Brent vs HAR | Brent DM | Henry Hub RMSE | Henry Hub vs HAR | Henry Hub DM |
|---|---:|---:|---:|---:|---:|---:|
| HAR (benchmark) | 0.453 | +0.0 % | n/a | 0.563 | +0.0 % | n/a |
| HAR-X: ridge on all features | 0.449 | +1.8 % | -0.8 (p=0.41) | 0.565 | -0.8 % | +0.6 (p=0.53) |
| Gradient boosting alone | 0.497 | -20.7 % | +6.0 (p=0.00) | 0.582 | -6.9 % | +2.4 (p=0.02) |
| HAR + boosting on residuals | 0.448 | +2.3 % | -2.0 (p=0.05) | 0.553 | +3.4 % | -1.8 (p=0.07) |
| HAR + LSTM on residuals | 0.451 | +0.7 % | -0.9 (p=0.37) | 0.564 | -0.5 % | +0.4 (p=0.70) |

- The HAR model, three lagged volatilities in a linear regression, is very hard to beat.
- **Gradient boosting used alone overfits and loses to HAR** on both markets.
- **Boosting fitted on the HAR residuals** (using VIX, the other market's volatility, recent returns and seasonality)
  is the only model that improves on HAR on both markets: +2.3 % on Brent (p = 0.05) and +3.4 % on Henry Hub (p = 0.07).
  By sub-period: Brent +4.3 % | +3.8 % | -0.5 %, Henry Hub +1.6 % | +5.5 % | +3.2 % (2008-14, 2015-19, 2020-26).
- The LSTM on residuals, with early stopping, ends up close to HAR: with about 4,000 training days per refit there is not
  much non-linear structure left for it to learn. Without early stopping it overfitted badly.

![Volatility forecasts](results/vol_forecast.png)

### 2. Direction classification: no edge, as expected

Accuracy on non-overlapping 5-day periods (so that the binomial test is valid):

| Market | Periods | Always majority class | Logistic regression | Gradient boosting |
|---|---:|---:|---:|---:|
| Brent | 943 | 52.4 % | 50.8 % (AUC 0.48) | 47.4 % (AUC 0.47) |
| Henry Hub | 943 | 49.8 % | 50.4 % (AUC 0.50) | 50.3 % (AUC 0.50) |

No model beats the naive baseline (best p-value vs baseline: 0.42). Volatility is forecastable, direction is not:
this is the result one should expect from liquid markets, and reporting it is part of the point.

### 3. Anomaly detection

Isolation Forest on daily moves scaled by trailing one-year volatility (Brent, Henry Hub, VIX), refitted every year, with
the flag threshold set on past data only (1 % contamination). Compared with a simple rule (largest absolute z-score above its own 99th percentile).

| | Isolation Forest | Max abs z-score rule |
|---|---:|---:|
| Days flagged (6,197 days tested) | 62 | 92 |
| Share of flags inside a stress episode | 39 % | 22 % |
| Lift vs base rate (7 % of days are in an episode) | 5.4× | 3.0× |
| Episodes with at least one flag (out of 6) | 4 | 6 |

| Episode | Dates | Isolation Forest flags | z-score flags |
|---|---|---:|---:|
| 9/11 and oil collapse | 2001-09-11 → 2001-11-30 | 2 | 1 |
| Global financial crisis | 2008-09-15 → 2009-03-31 | 6 | 3 |
| OPEC decides not to cut | 2014-11-27 → 2015-01-31 | 4 | 2 |
| Covid crash, negative WTI | 2020-02-24 → 2020-05-31 | 12 | 9 |
| Texas freeze (Henry Hub spike) | 2021-02-10 → 2021-02-28 | 0 | 4 |
| Russia-Ukraine energy crisis | 2022-02-24 → 2022-09-30 | 0 | 1 |

The Isolation Forest is more precise (flags concentrate in real stress periods), the simple rule has more recall:
it catches the single-market Texas freeze in Henry Hub that a multivariate detector scores as less unusual, and
the slower-moving 2022 crisis is mostly a high-volatility regime, not a series of individually abnormal days.

![Anomalies](results/anomalies.png)

## Method notes

- Target: log of annualised realised volatility over t+1..t+5, floored at 1 % (stale gas prices can give five zero returns).
- Features at t use data up to the close of t only; a test checks that changing future data leaves past features unchanged.
- WTI is in the data set but not modelled: it settled at -37 USD/bbl on 20 April 2020, so log returns do not exist.

## Tests

`python -m pytest -q` (7 tests): target alignment, no look-ahead in features, HAR forecasts GARCH volatility,
Diebold-Mariano sign, no direction edge on unpredictable synthetic returns, injected shocks are flagged,
the LSTM learns a simple sequence rule.

## Run it
```bash
pip install -r requirements.txt   # for a CPU-only torch: pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pytest -q
python -m scripts.run_all         # ~2 minutes
```

Data snapshot in [`data/energy_daily.csv`](data/energy_daily.csv); `python -c "from emlf.data import download; download()"`
refreshes it from the [datasets/oil-prices](https://github.com/datasets/oil-prices), [natural-gas](https://github.com/datasets/natural-gas)
and [finance-vix](https://github.com/datasets/finance-vix) mirrors.

## Roadmap
- [ ] Intraday data for realised volatility (5-minute returns) instead of daily squared returns.
- [ ] Implied volatility (OVX) as a feature and as a benchmark.
- [ ] Conformal prediction intervals for the volatility forecast.
- [ ] Day-ahead power price forecasting on ENTSO-E data.

## License
MIT
