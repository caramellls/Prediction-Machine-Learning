"""Random Forest training and recursive daily demand forecasting."""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from prediction_ml.features import make_next_features, make_supervised_frame


MIN_TRAINING_ROWS = 10


def fit_model(
    features: pd.DataFrame,
    target: pd.Series,
) -> RandomForestRegressor:
    """Fit the fixed first-release Random Forest model."""
    if len(features) < MIN_TRAINING_ROWS:
        raise ValueError(
            f"At least {MIN_TRAINING_ROWS} complete training rows are required."
        )

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(features, target)
    return model


def _validate_horizon(horizon: int) -> None:
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
        raise ValueError("horizon must be a positive integer.")


def forecast_with_model(
    history: pd.Series,
    model: RandomForestRegressor,
    horizon: int = 7,
) -> pd.Series:
    """Recursively forecast future demand using an already-fitted model."""
    _validate_horizon(horizon)
    if len(history) < 28:
        raise ValueError("At least 28 daily observations are required to forecast.")

    working_history = history.astype(float).copy()
    forecasts: list[float] = []
    forecast_dates: list[pd.Timestamp] = []

    for _ in range(horizon):
        next_features = make_next_features(working_history)
        next_date = next_features.index[0]
        prediction = max(0.0, float(model.predict(next_features)[0]))
        forecasts.append(prediction)
        forecast_dates.append(next_date)
        working_history = pd.concat(
            [
                working_history,
                pd.Series([prediction], index=pd.DatetimeIndex([next_date])),
            ]
        )

    return pd.Series(
        forecasts,
        index=pd.DatetimeIndex(forecast_dates),
        name="forecast",
    )


def forecast_demand(series: pd.Series, horizon: int = 7) -> pd.Series:
    """Forecast non-negative demand values for the next consecutive days."""
    _validate_horizon(horizon)
    features, target = make_supervised_frame(series)
    if len(features) < MIN_TRAINING_ROWS:
        minimum_history = 28 + MIN_TRAINING_ROWS
        raise ValueError(
            f"At least {minimum_history} daily observations are required "
            "to forecast demand."
        )

    model = fit_model(features, target)
    return forecast_with_model(series, model, horizon)
