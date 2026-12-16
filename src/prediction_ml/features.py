"""Lag and calendar feature construction for daily demand."""

from __future__ import annotations

import pandas as pd


LAGS = (1, 7, 14, 28)
FEATURE_COLUMNS = tuple([*(f"lag_{lag}" for lag in LAGS), "day_of_week"])


def make_supervised_frame(series: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Create lag features and aligned targets, omitting incomplete lag rows."""
    features = pd.DataFrame(
        {f"lag_{lag}": series.shift(lag) for lag in LAGS},
        index=series.index,
    )
    features["day_of_week"] = series.index.day_of_week
    target = series.astype(float).rename(series.name or "demand")
    complete = features.notna().all(axis=1) & target.notna()
    return features.loc[complete], target.loc[complete]


def make_next_features(history: pd.Series) -> pd.DataFrame:
    """Create one feature row for the day immediately after the history."""
    if len(history) < max(LAGS):
        raise ValueError(f"At least {max(LAGS)} daily observations are required.")

    next_date = history.index[-1] + pd.Timedelta(days=1)
    values = {
        f"lag_{lag}": float(history.iloc[-lag])
        for lag in LAGS
    }
    values["day_of_week"] = next_date.day_of_week
    return pd.DataFrame([values], index=pd.DatetimeIndex([next_date]))[
        list(FEATURE_COLUMNS)
    ]
