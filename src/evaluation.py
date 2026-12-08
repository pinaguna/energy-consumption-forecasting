"""Things every model shares: the train/validation/test split, the error metrics,
and saving predictions so that compare_models.py can read them later.

Task: day-ahead forecasting. At midnight we predict the 24 hours of the next day,
using only data up to the end of the previous day.
"""
import numpy as np
import pandas as pd

from preprocess import ROOT

# Time-based split (never shuffle a time series: we train on the past, test on the future)
TRAIN_END = "2015-12-31 23:00"
VAL_START, VAL_END = "2016-01-01 00:00", "2016-12-31 23:00"
TEST_START, TEST_END = "2017-01-01 00:00", "2018-08-02 23:00"  # last full day in the data

PRED_DIR = ROOT / "results" / "predictions"
PRED_DIR.mkdir(parents=True, exist_ok=True)


def metrics(y_true, y_pred) -> dict:
    """MAE, RMSE (MW), MAPE (%) and R2."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_true - y_pred
    return {
        "MAE": np.mean(np.abs(err)),
        "RMSE": np.sqrt(np.mean(err ** 2)),
        "MAPE": np.mean(np.abs(err / y_true)) * 100,
        "R2": 1 - np.sum(err ** 2) / np.sum((y_true - y_true.mean()) ** 2),
    }


def print_metrics(name: str, m: dict):
    print(f"{name:<25} MAE {m['MAE']:7.1f}  RMSE {m['RMSE']:7.1f}  "
          f"MAPE {m['MAPE']:5.2f}%  R2 {m['R2']:.3f}")


def save_predictions(name: str, y_true: pd.Series, y_pred) -> None:
    """Save actual vs predicted values of the test period to results/predictions/<name>.csv"""
    out = pd.DataFrame({"actual": y_true.values, "predicted": np.asarray(y_pred)},
                       index=y_true.index)
    out.index.name = "Datetime"
    out.to_csv(PRED_DIR / f"{name}.csv")
