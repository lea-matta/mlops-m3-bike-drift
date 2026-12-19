"""Read the original UCI data and maintain strict temporal boundaries."""
import pandas as pd
from .config import *

def load_data(path=None):
    df = pd.read_csv(path or DATA / "hour.csv")
    df["timestamp"] = pd.to_datetime(df.dteday) + pd.to_timedelta(df.hr, unit="h")
    df = df.sort_values("timestamp").reset_index(drop=True)
    if df.timestamp.duplicated().any() or df[FEATURES + [TARGET]].isna().any().any():
        raise ValueError("Unexpected duplicate timestamps or missing features/target")
    return df[["timestamp", *FEATURES, TARGET]]

def split(df):
    train = df[df.timestamp < TRAIN_END].copy()
    validation = df[(df.timestamp >= TRAIN_END) & (df.timestamp < PRODUCTION_START)].copy()
    production = df[df.timestamp >= PRODUCTION_START].copy()
    return train, validation, production

def weeks(df):
    """Seven-day buckets anchored at first production day; exclude truncated final week."""
    for start in pd.date_range(PRODUCTION_START, df.timestamp.max().normalize(), freq="7D"):
        end = start + pd.Timedelta(days=7)
        # Missing individual hours are natural in this dataset; only drop truncated final week.
        if end > df.timestamp.max().normalize() + pd.Timedelta(days=1):
            break
        current = df[(df.timestamp >= start) & (df.timestamp < end)]
        if len(current):
            yield start, end, current.copy()

def references(history, validation, start, end):
    """Only information strictly before the prediction window is eligible."""
    yield "fixed", validation.copy()
    rolling = history[(history.timestamp >= start - pd.Timedelta(days=28)) & (history.timestamp < start)]
    if not rolling.empty:
        yield "rolling", rolling.copy()
    if start.year == 2012:
        previous = start - pd.DateOffset(years=1)
        seasonal = history[(history.timestamp >= previous) & (history.timestamp < previous + pd.Timedelta(days=7))]
        if not seasonal.empty:
            yield "seasonal", seasonal.copy()
