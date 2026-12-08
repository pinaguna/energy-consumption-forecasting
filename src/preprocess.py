"""Load and clean the Dayton hourly energy consumption data.

The raw file is not sorted by time and has two daylight-saving artefacts:
- in autumn the 02:00 hour appears twice (clock goes back) -> we average the two values
- in spring the 02:00 hour is missing (clock goes forward) -> we fill it by linear interpolation
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "DAYTON_hourly.csv"


def load_series(path: Path = RAW_PATH, verbose: bool = False) -> pd.Series:
    """Return a clean, continuous hourly series of consumption in MW."""
    df = pd.read_csv(path, parse_dates=["Datetime"])
    n_raw = len(df)
    n_dup = int(df["Datetime"].duplicated().sum())

    # 1) sort by time and average duplicated hours
    s = df.groupby("Datetime")["DAYTON_MW"].mean().sort_index()

    # 2) put the series on a complete hourly grid and fill missing hours
    full_index = pd.date_range(s.index.min(), s.index.max(), freq="h")
    n_missing = len(full_index.difference(s.index))
    s = s.reindex(full_index).interpolate(method="time")
    s.index.name = "Datetime"
    s.name = "MW"

    if verbose:
        print(f"raw rows: {n_raw}, duplicated hours averaged: {n_dup}, "
              f"missing hours interpolated: {n_missing}, final rows: {len(s)}")
    return s


if __name__ == "__main__":
    series = load_series(verbose=True)
    print(series.head())
