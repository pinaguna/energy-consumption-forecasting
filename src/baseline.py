"""Baseline models: the simplest possible forecasts.

A real model is only useful if it beats these. Both only use data from before the
forecast day, so they follow the day-ahead rule.
- "yesterday":  consumption at the same hour yesterday   (24 hours ago)
- "last week":  consumption at the same hour last week   (168 hours ago)

Run:  .venv\\Scripts\\python.exe src\\baseline.py
"""
from evaluation import TEST_END, TEST_START, metrics, print_metrics, save_predictions
from preprocess import load_series

s = load_series()
y_test = s[TEST_START:TEST_END]

for name, lag in [("baseline_yesterday", 24), ("baseline_last_week", 168)]:
    y_pred = s.shift(lag)[TEST_START:TEST_END]  # shift moves the series 'lag' hours forward
    print_metrics(name, metrics(y_test, y_pred))
    save_predictions(name, y_test, y_pred)
