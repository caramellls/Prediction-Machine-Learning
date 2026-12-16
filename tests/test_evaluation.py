from __future__ import annotations

import pandas as pd
import pytest
from sklearn.metrics import mean_absolute_error

from prediction_ml.evaluation import evaluate_forecast


def daily_series(days: int = 100) -> pd.Series:
    index = pd.date_range("2025-01-01", periods=days, freq="D")
    values = [80 + (day % 7) * 3 + day // 20 for day in range(days)]
    return pd.Series(values, index=index, name="demand", dtype=float)


def test_evaluate_forecast_uses_eight_ordered_folds_and_two_baselines():
    result = evaluate_forecast(daily_series())
    predictions = result.fold_predictions

    assert predictions.columns.tolist() == [
        "fold",
        "train_end",
        "date",
        "actual",
        "model_prediction",
        "seasonal_naive_prediction",
        "last_value_prediction",
    ]
    assert predictions["fold"].nunique() == 8
    assert predictions.groupby("fold").size().tolist() == [7] * 8
    assert (predictions["train_end"] < predictions["date"]).all()
    assert result.model_mae == pytest.approx(
        mean_absolute_error(predictions["actual"], predictions["model_prediction"])
    )
    assert result.baseline_mae == pytest.approx(
        mean_absolute_error(
            predictions["actual"], predictions["seasonal_naive_prediction"]
        )
    )
    assert result.last_value_mae == pytest.approx(
        mean_absolute_error(predictions["actual"], predictions["last_value_prediction"])
    )
    assert 0 <= result.model_wape_percent
    assert result.split_count == 8


def test_evaluate_forecast_rejects_too_little_history_for_three_folds():
    with pytest.raises(ValueError, match="(?i)at least 59"):
        evaluate_forecast(daily_series(58))


def test_evaluate_forecast_uses_fewer_folds_when_history_is_shorter():
    result = evaluate_forecast(daily_series(80))

    assert result.split_count == 6
    assert result.fold_predictions["fold"].nunique() == 6


def test_evaluate_forecast_requires_a_positive_integer_horizon():
    with pytest.raises(ValueError, match="positive integer"):
        evaluate_forecast(daily_series(), horizon=0)
