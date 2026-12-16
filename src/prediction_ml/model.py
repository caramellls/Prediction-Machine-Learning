"""Ridge regression on daily changes with recursive forecasting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prediction_ml.features import make_next_features, make_supervised_frame


MIN_TRAINING_ROWS = 10
MODEL_NAME = "ridge-daily-change"
MODEL_FORMAT_VERSION = 1


def fit_model(features: pd.DataFrame, target_change: pd.Series) -> Any:
    """Fit a scaled Ridge model to one-day target changes."""
    if len(features) < MIN_TRAINING_ROWS:
        raise ValueError(
            f"At least {MIN_TRAINING_ROWS} complete training rows are required."
        )
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    model.fit(features, target_change)
    return model


def _validate_horizon(horizon: int) -> None:
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
        raise ValueError("horizon must be a positive integer.")


def _expected_features(model: Any) -> list[str] | None:
    names = getattr(model, "feature_names_in_", None)
    return list(names) if names is not None else None


def forecast_with_model(
    history: pd.Series,
    model: Any,
    horizon: int = 7,
    *,
    future_exogenous: pd.DataFrame | None = None,
    enforce_non_negative: bool = True,
) -> pd.Series:
    """Forecast target changes recursively and add each change to the latest value."""
    _validate_horizon(horizon)
    if len(history) < 28:
        raise ValueError("At least 28 daily observations are required to forecast.")
    expected_dates = pd.date_range(
        history.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D"
    )
    expected_columns = _expected_features(model)

    if future_exogenous is not None:
        if not future_exogenous.index.equals(expected_dates):
            raise ValueError(
                "Future feature dates must cover every forecast date exactly."
            )
        if future_exogenous.isna().any().any():
            raise ValueError("Future feature data cannot contain blank values.")

    has_exogenous_features = expected_columns is not None and any(
        name not in {
            "lag_1", "lag_7", "lag_14", "lag_28",
            "change_1", "change_2", "change_3", "change_7",
            "distance_from_mean_7", "distance_from_mean_28", "day_of_week",
        }
        for name in expected_columns
    )
    if has_exogenous_features and future_exogenous is None:
        raise ValueError(
            "This model requires known future feature values for every forecast date."
        )
    if future_exogenous is not None and expected_columns is not None:
        base_names = {
            "lag_1", "lag_7", "lag_14", "lag_28",
            "change_1", "change_2", "change_3", "change_7",
            "distance_from_mean_7", "distance_from_mean_28", "day_of_week",
        }
        required_external = [name for name in expected_columns if name not in base_names]
        if list(future_exogenous.columns) != required_external:
            raise ValueError(
                "Future feature columns must match model columns in the same order: "
                + ", ".join(required_external)
            )

    working_history = history.astype(float).copy()
    forecasts: list[float] = []
    for step, next_date in enumerate(expected_dates):
        future_values = (
            future_exogenous.iloc[step]
            if future_exogenous is not None
            else None
        )
        next_features = make_next_features(working_history, future_values)
        prediction = float(working_history.iloc[-1]) + float(
            model.predict(next_features)[0]
        )
        if enforce_non_negative:
            prediction = max(0.0, prediction)
        forecasts.append(prediction)
        working_history.loc[next_date] = prediction

    return pd.Series(forecasts, index=expected_dates, name="forecast")


def forecast_demand(
    series: pd.Series,
    horizon: int = 7,
    *,
    exogenous: pd.DataFrame | None = None,
    future_exogenous: pd.DataFrame | None = None,
    enforce_non_negative: bool = True,
    model: Any | None = None,
) -> pd.Series:
    """Fit (unless supplied) and forecast a daily numeric target."""
    _validate_horizon(horizon)
    features, target_change = make_supervised_frame(series, exogenous)
    if len(features) < MIN_TRAINING_ROWS:
        minimum_history = 28 + MIN_TRAINING_ROWS
        raise ValueError(
            f"At least {minimum_history} daily observations are required to forecast."
        )
    fitted_model = model if model is not None else fit_model(features, target_change)
    return forecast_with_model(
        series,
        fitted_model,
        horizon,
        future_exogenous=future_exogenous,
        enforce_non_negative=enforce_non_negative,
    )


def save_model_artifact(
    path: Path,
    model: Any,
    *,
    target_column: str,
    feature_columns: list[str],
    enforce_non_negative: bool,
    evaluation_metrics: dict[str, object] | None = None,
) -> Path:
    """Persist a fitted model and the metadata required to reuse it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "format_version": MODEL_FORMAT_VERSION,
            "model_name": MODEL_NAME,
            "model": model,
            "target_column": target_column,
            "feature_columns": list(feature_columns),
            "enforce_non_negative": enforce_non_negative,
            "evaluation_metrics": evaluation_metrics,
        },
        path,
    )
    return path


def load_model_artifact(path: Path) -> dict[str, object]:
    """Load a trusted project model artifact and validate its schema version."""
    artifact = joblib.load(Path(path))
    if not isinstance(artifact, dict) or artifact.get("format_version") != MODEL_FORMAT_VERSION:
        raise ValueError("Unsupported or invalid model artifact format.")
    if artifact.get("model_name") != MODEL_NAME:
        raise ValueError("The saved artifact is not a compatible forecast model.")
    return artifact
