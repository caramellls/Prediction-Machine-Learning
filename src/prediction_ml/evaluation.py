"""Rolling-origin evaluation against simple time-series baselines."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

from prediction_ml.features import make_supervised_frame
from prediction_ml.model import MIN_TRAINING_ROWS, fit_model, forecast_with_model


MAX_SPLITS = 8
MIN_SPLITS = 3


@dataclass(frozen=True)
class EvaluationResult:
    model_mae: float
    seasonal_naive_mae: float
    last_value_mae: float
    model_wape_percent: float
    seasonal_naive_wape_percent: float
    last_value_wape_percent: float
    split_count: int
    fold_predictions: pd.DataFrame

    @property
    def baseline_mae(self) -> float:
        """Backward-compatible name for the seasonal-naive baseline MAE."""
        return self.seasonal_naive_mae

    @property
    def best_baseline_mae(self) -> float:
        return min(self.seasonal_naive_mae, self.last_value_mae)

    @property
    def best_baseline_name(self) -> str:
        if self.last_value_mae < self.seasonal_naive_mae:
            return "last_value"
        return "seasonal_naive"

    @property
    def model_beats_baselines(self) -> bool:
        return self.model_mae < self.best_baseline_mae


def _validate_horizon(horizon: int) -> None:
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
        raise ValueError("horizon must be a positive integer.")


def _seasonal_naive(history: pd.Series, horizon: int) -> pd.Series:
    last_week = history.iloc[-7:].to_numpy(dtype=float)
    values = [float(last_week[offset % 7]) for offset in range(horizon)]
    dates = pd.date_range(
        history.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D"
    )
    return pd.Series(values, index=dates, name="seasonal_naive_prediction")


def _last_value(history: pd.Series, horizon: int) -> pd.Series:
    dates = pd.date_range(
        history.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D"
    )
    return pd.Series(
        np.repeat(float(history.iloc[-1]), horizon),
        index=dates,
        name="last_value_prediction",
    )


def _wape_percent(actual: pd.Series, predicted: pd.Series) -> float:
    denominator = float(np.abs(actual.to_numpy(dtype=float)).sum())
    error = float(np.abs(actual.to_numpy(dtype=float) - predicted.to_numpy(dtype=float)).sum())
    if denominator == 0.0:
        return 0.0 if error == 0.0 else 100.0
    return 100.0 * error / denominator


def evaluate_forecast(
    series: pd.Series,
    horizon: int = 7,
    *,
    exogenous: pd.DataFrame | None = None,
    enforce_non_negative: bool = True,
) -> EvaluationResult:
    """Evaluate up to eight expanding rolling-origin folds, with at least three."""
    _validate_horizon(horizon)
    features, target_change = make_supervised_frame(series, exogenous)
    available_splits = (len(features) - MIN_TRAINING_ROWS) // horizon
    split_count = min(MAX_SPLITS, available_splits)
    if split_count < MIN_SPLITS:
        minimum_history = 28 + MIN_TRAINING_ROWS + MIN_SPLITS * horizon
        raise ValueError(
            f"At least {minimum_history} daily observations are required for "
            f"{MIN_SPLITS} evaluation folds at horizon {horizon}."
        )

    splitter = TimeSeriesSplit(n_splits=split_count, test_size=horizon)
    fold_frames: list[pd.DataFrame] = []
    for fold_number, (train_positions, test_positions) in enumerate(
        splitter.split(features), start=1
    ):
        train_features = features.iloc[train_positions]
        train_target = target_change.iloc[train_positions]
        train_end = pd.Timestamp(train_features.index[-1])
        history = series.loc[:train_end]
        fold_model = fit_model(train_features, train_target)
        fold_external = None
        if exogenous is not None:
            test_dates_for_features = pd.date_range(
                history.index[-1] + pd.Timedelta(days=1),
                periods=horizon,
                freq="D",
            )
            fold_external = exogenous.loc[test_dates_for_features]
        model_forecast = forecast_with_model(
            history,
            fold_model,
            horizon,
            future_exogenous=fold_external,
            enforce_non_negative=enforce_non_negative,
        )
        seasonal_forecast = _seasonal_naive(history, horizon)
        last_value_forecast = _last_value(history, horizon)
        test_dates = target_change.index[test_positions]
        actual = series.loc[test_dates]
        fold_frames.append(
            pd.DataFrame(
                {
                    "fold": fold_number,
                    "train_end": train_end,
                    "date": test_dates,
                    "actual": actual.to_numpy(dtype=float),
                    "model_prediction": model_forecast.to_numpy(dtype=float),
                    "seasonal_naive_prediction": seasonal_forecast.to_numpy(dtype=float),
                    "last_value_prediction": last_value_forecast.to_numpy(dtype=float),
                }
            )
        )

    predictions = pd.concat(fold_frames, ignore_index=True)
    actuals = predictions["actual"]
    model_predictions = predictions["model_prediction"]
    seasonal_predictions = predictions["seasonal_naive_prediction"]
    last_value_predictions = predictions["last_value_prediction"]
    return EvaluationResult(
        model_mae=float(mean_absolute_error(actuals, model_predictions)),
        seasonal_naive_mae=float(mean_absolute_error(actuals, seasonal_predictions)),
        last_value_mae=float(mean_absolute_error(actuals, last_value_predictions)),
        model_wape_percent=_wape_percent(actuals, model_predictions),
        seasonal_naive_wape_percent=_wape_percent(actuals, seasonal_predictions),
        last_value_wape_percent=_wape_percent(actuals, last_value_predictions),
        split_count=split_count,
        fold_predictions=predictions,
    )
