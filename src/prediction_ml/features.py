"""Lag, change, rolling-level, calendar, and known-future features."""

from __future__ import annotations

import pandas as pd


LAGS = (1, 7, 14, 28)
CHANGE_LAGS = (1, 2, 3, 7)
BASE_FEATURE_COLUMNS = (
    *(f"lag_{lag}" for lag in LAGS),
    *(f"change_{lag}" for lag in CHANGE_LAGS),
    "distance_from_mean_7",
    "distance_from_mean_28",
    "day_of_week",
)


def _validate_exogenous(series: pd.Series, exogenous: pd.DataFrame | None) -> None:
    if exogenous is None:
        return
    if not exogenous.index.equals(series.index):
        raise ValueError("Feature data dates must exactly match target dates.")
    if exogenous.columns.has_duplicates:
        raise ValueError("Feature column names must be unique.")
    collisions = set(exogenous.columns).intersection(BASE_FEATURE_COLUMNS)
    if collisions:
        raise ValueError(
            "Feature column name conflicts with a generated model feature: "
            + ", ".join(sorted(collisions))
        )
    if exogenous.isna().any().any():
        raise ValueError("Feature data cannot contain blank values.")


def make_supervised_frame(
    series: pd.Series,
    exogenous: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Build features known at each target date and one-day-change labels."""
    _validate_exogenous(series, exogenous)
    features = pd.DataFrame(index=series.index)
    for lag in LAGS:
        features[f"lag_{lag}"] = series.shift(lag)
    for lag in CHANGE_LAGS:
        features[f"change_{lag}"] = series.shift(1) - series.shift(lag + 1)
    previous = series.shift(1)
    features["distance_from_mean_7"] = previous - series.shift(1).rolling(7).mean()
    features["distance_from_mean_28"] = previous - series.shift(1).rolling(28).mean()
    features["day_of_week"] = series.index.day_of_week
    if exogenous is not None:
        features = features.join(exogenous)

    change_target = (series.astype(float) - series.shift(1)).rename("target_change")
    complete = features.notna().all(axis=1) & change_target.notna()
    return features.loc[complete], change_target.loc[complete]


def make_next_features(
    history: pd.Series,
    exogenous_values: pd.Series | None = None,
) -> pd.DataFrame:
    """Create a single feature row for the date after the observed history."""
    if len(history) < max(LAGS):
        raise ValueError(f"At least {max(LAGS)} daily observations are required.")

    next_date = history.index[-1] + pd.Timedelta(days=1)
    values: dict[str, float | int] = {
        f"lag_{lag}": float(history.iloc[-lag]) for lag in LAGS
    }
    for lag in CHANGE_LAGS:
        values[f"change_{lag}"] = float(history.iloc[-1] - history.iloc[-lag - 1])
    values["distance_from_mean_7"] = float(
        history.iloc[-1] - history.iloc[-7:].mean()
    )
    values["distance_from_mean_28"] = float(
        history.iloc[-1] - history.iloc[-28:].mean()
    )
    values["day_of_week"] = next_date.day_of_week
    if exogenous_values is not None:
        values.update({str(name): float(value) for name, value in exogenous_values.items()})
    return pd.DataFrame([values], index=pd.DatetimeIndex([next_date]))
