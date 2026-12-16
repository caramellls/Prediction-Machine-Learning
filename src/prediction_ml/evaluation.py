"""Time-ordered evaluation and seasonal-naive comparison."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

from prediction_ml.features import make_supervised_frame
from prediction_ml.model import fit_model, forecast_with_model


N_SPLITS = 3
MIN_TRAINING_ROWS = 10


@dataclass(frozen=True)
class EvaluationResult:
    model_mae: float
    baseline_mae: float
    fold_predictions: pd.DataFrame


def _validate_horizon(horizon: int) -> None:
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
        raise ValueError("horizon must be a positive integer.")


def _seasonal_naive(history: pd.Series, horizon: int) -> pd.Series:
    last_week = history.iloc[-7:].to_numpy(dtype=float)
    values = [float(last_week[offset % 7]) for offset in range(horizon)]
    dates = pd.date_range(history.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    return pd.Series(values, index=dates, name="baseline_prediction")


def evaluate_forecast(
    series: pd.Series,
    horizon: int = 7,
) -> EvaluationResult:
    """Evaluate recursive forecasts on three expanding time-ordered folds."""
    _validate_horizon(horizon)
    features, target = make_supervised_frame(series)
    minimum_history = 28 + N_SPLITS * horizon + MIN_TRAINING_ROWS
    if len(features) < N_SPLITS * horizon + MIN_TRAINING_ROWS:
        raise ValueError(
            f"At least {minimum_history} daily observations are required "
            "for three evaluation folds."
        )

    splitter = TimeSeriesSplit(n_splits=N_SPLITS, test_size=horizon)
    fold_frames: list[pd.DataFrame] = []

    for fold_number, (train_positions, test_positions) in enumerate(
        splitter.split(features), start=1
    ):
        train_features = features.iloc[train_positions]
        train_target = target.iloc[train_positions]
        train_end = pd.Timestamp(train_target.index[-1])
        history = series.loc[:train_end]
        model = fit_model(train_features, train_target)
        model_forecast = forecast_with_model(history, model, horizon)
        baseline_forecast = _seasonal_naive(history, horizon)
        test_dates = target.index[test_positions]
        actual = series.loc[test_dates]

        fold_frames.append(
            pd.DataFrame(
                {
                    "fold": fold_number,
                    "train_end": train_end,
                    "date": test_dates,
                    "actual": actual.to_numpy(dtype=float),
                    "model_prediction": model_forecast.to_numpy(dtype=float),
                    "baseline_prediction": baseline_forecast.to_numpy(dtype=float),
                }
            )
        )

    fold_predictions = pd.concat(fold_frames, ignore_index=True)
    model_mae = float(
        mean_absolute_error(
            fold_predictions["actual"],
            fold_predictions["model_prediction"],
        )
    )
    baseline_mae = float(
        mean_absolute_error(
            fold_predictions["actual"],
            fold_predictions["baseline_prediction"],
        )
    )
    return EvaluationResult(model_mae, baseline_mae, fold_predictions)
