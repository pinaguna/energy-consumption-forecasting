"""Feature engineering for the machine learning models.

Day-ahead rule: at midnight we forecast all 24 hours of day D, so every feature
may only use data up to 23:00 of day D-1. That is why all lags are >= 24 hours
and the "previous day" statistics come from day D-1.
"""
import holidays
import pandas as pd

us_holidays = holidays.US(state="OH", years=range(2004, 2019))


def make_features(s: pd.Series) -> pd.DataFrame:
    idx = s.index
    day = idx.normalize()                      # midnight of the forecast day D
    prev_day = day - pd.Timedelta(days=1)      # day D-1 (fully known at forecast time)

    X = pd.DataFrame(index=idx)

    # --- calendar features (known in advance for any future date)
    X["hour"] = idx.hour
    X["day_of_week"] = idx.day_of_week
    X["month"] = idx.month
    X["day_of_year"] = idx.day_of_year
    X["is_weekend"] = (idx.day_of_week >= 5).astype(int)
    X["is_holiday"] = [int(d in us_holidays) for d in idx.date]

    # --- lag features: same hour 1, 2, 7 and 14 days before
    for days in (1, 2, 7, 14):
        X[f"lag_{days * 24}h"] = s.shift(days * 24)

    # --- statistics of the previous day D-1
    daily = s.groupby(s.index.normalize()).agg(["mean", "min", "max"])
    for col in ("mean", "min", "max"):
        X[f"prev_day_{col}"] = daily[col].reindex(prev_day).values

    # --- mean of the last 7 full days (D-7 ... D-1): the recent level
    X["last_7_days_mean"] = daily["mean"].rolling(7).mean().reindex(prev_day).values

    # --- last value known at forecast time (23:00 of D-1)
    X["last_known_value"] = s.reindex(day - pd.Timedelta(hours=1)).values
    return X
