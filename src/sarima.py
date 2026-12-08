"""SARIMAX: classical statistical time series model.

SARIMA(p,d,q)(P,D,Q,24) models the daily (24 h) cycle. The weekly cycle (168 h) would make
the model far too slow, so instead we give it day-of-week and holiday flags as
exogenous variables (the "X" in SARIMAX).

SARIMA cannot be fitted on 11 years of hourly data in reasonable time, so it is fitted on
the last weeks of the training period. After that the parameters stay fixed: every day we
forecast the next 24 hours, then give the model that day's real values (extend) and move on.

Steps:
1. Fit several candidate orders on the training window.
2. Forecast every day of 2016 (validation) with each candidate, pick the lowest MAE.
3. Continue with the best model through the test period and save its predictions.

Run:  .venv\\Scripts\\python.exe src\\sarima.py      (takes about 5 minutes)
"""
import time
import warnings

import holidays
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from evaluation import (TEST_END, TEST_START, TRAIN_END, VAL_END, VAL_START,
                        metrics, print_metrics, save_predictions)
from preprocess import ROOT, load_series

warnings.filterwarnings("ignore")  # statsmodels prints many convergence notes

TRAIN_WEEKS = 8  # length of the fitting window (a hyperparameter)
CANDIDATES = [  # (order, seasonal_order) chosen from the ACF/PACF plots
    ((1, 0, 1), (1, 1, 1, 24)),
    ((2, 0, 1), (1, 1, 1, 24)),
    ((1, 0, 2), (1, 1, 1, 24)),
    ((2, 0, 2), (1, 1, 1, 24)),
    ((1, 0, 1), (0, 1, 1, 24)),
    ((2, 0, 1), (0, 1, 1, 24)),
    ((1, 0, 2), (0, 1, 1, 24)),
    ((2, 0, 2), (0, 1, 1, 24)),
]

FIG_DIR = ROOT / "figures" / "models"
FIG_DIR.mkdir(parents=True, exist_ok=True)
us_holidays = holidays.US(state="OH", years=range(2004, 2019))


def exog(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Day-of-week dummies (Monday is the reference) + holiday flag."""
    X = pd.DataFrame(index=index)
    for d in range(1, 7):
        X[f"dow_{d}"] = (index.day_of_week == d).astype(float)
    X["holiday"] = [float(day in us_holidays) for day in index.date]
    return X


def day_ahead(result, y: pd.Series):
    """Forecast y day by day. Returns the forecasts and the result updated with all of y."""
    forecasts = []
    for _, day in y.groupby(y.index.date):
        forecasts.append(result.forecast(len(day), exog=exog(day.index)))  # predict tomorrow
        result = result.extend(day, exog=exog(day.index))  # then learn tomorrow's real values
    return pd.concat(forecasts), result


s = load_series()
y_fit = s[pd.Timestamp(TRAIN_END) - pd.Timedelta(weeks=TRAIN_WEEKS) + pd.Timedelta(hours=1):TRAIN_END]
y_val = s[VAL_START:VAL_END]
y_test = s[TEST_START:TEST_END]
print(f"fitting window: {y_fit.index[0]} -> {y_fit.index[-1]} ({len(y_fit)} hours)\n")

# ---- 1-2) fit candidates and compare them on the validation year
rows, models = [], {}
for order, seasonal in CANDIDATES:
    t0 = time.time()
    res = SARIMAX(y_fit, exog=exog(y_fit.index), order=order, seasonal_order=seasonal).fit(disp=False)
    val_pred, res_after_val = day_ahead(res, y_val)
    m = metrics(y_val, val_pred)
    name = f"SARIMA{order}{seasonal[:3]}24"
    rows.append({"model": name, "AIC": round(res.aic), **{k: round(v, 3) for k, v in m.items()},
                 "fit_seconds": round(time.time() - t0, 1)})
    models[name] = (res, res_after_val)
    print_metrics(name, m)

table = pd.DataFrame(rows).sort_values("MAE")
table.to_csv(ROOT / "results" / "sarima_order_search.csv", index=False)
best = table.iloc[0]["model"]
print(f"\nbest on validation: {best}")

# ---- 3) test: continue from the end of 2016 with the best model
best_res, best_after_val = models[best]
test_pred, _ = day_ahead(best_after_val, y_test)
m = metrics(y_test, test_pred)
print_metrics("SARIMA test", m)
save_predictions("sarima", y_test, test_pred.values)

print("\nestimated parameters of the best model:")
print(best_res.params.round(3).to_string())

fig = best_res.plot_diagnostics(figsize=(12, 8))
fig.suptitle(f"Residual diagnostics of {best} (fitting window)")
fig.tight_layout()
fig.savefig(FIG_DIR / "sarima_diagnostics.png", dpi=150)
