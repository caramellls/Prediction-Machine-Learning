from __future__ import annotations

import pandas as pd
import pytest

from prediction_ml.model import (
    fit_model,
    forecast_demand,
    forecast_with_model,
    load_model_artifact,
    save_model_artifact,
)
from prediction_ml.features import make_supervised_frame


def daily_series(days: int = 90) -> pd.Series:
    index = pd.date_range("2025-01-01", periods=days, freq="D")
    values = [80 + (day % 7) * 3 + day // 20 for day in range(days)]
    return pd.Series(values, index=index, name="demand", dtype=float)


def test_forecast_demand_returns_deterministic_nonnegative_future_values():
    series = daily_series()

    first = forecast_demand(series)
    second = forecast_demand(series)

    assert len(first) == 7
    assert first.index.tolist() == pd.date_range(
        series.index[-1] + pd.Timedelta(days=1), periods=7, freq="D"
    ).tolist()
    assert first.name == "forecast"
    assert (first >= 0).all()
    pd.testing.assert_series_equal(first, second)


def test_forecast_demand_rejects_too_little_history():
    with pytest.raises(ValueError, match="(?i)at least 38"):
        forecast_demand(daily_series(37))


def test_forecast_demand_requires_a_positive_integer_horizon():
    with pytest.raises(ValueError, match="positive integer"):
        forecast_demand(daily_series(), horizon=0)


def test_negative_targets_are_supported_when_non_negative_clamp_is_disabled():
    index = pd.date_range("2025-01-01", periods=90, freq="D")
    series = pd.Series([100.0 - 2 * day for day in range(90)], index=index)

    forecast = forecast_demand(series, horizon=3, enforce_non_negative=False)

    assert (forecast < 0).all()


def test_forecast_requires_known_future_features_for_exogenous_model():
    series = daily_series()
    historical = pd.DataFrame({"promotion": [step % 2 for step in range(len(series))]}, index=series.index)
    features, target = make_supervised_frame(series, historical)
    model = fit_model(features, target)

    with pytest.raises(ValueError, match="requires known future feature"):
        forecast_with_model(series, model, horizon=2)


def test_saved_model_artifact_can_be_loaded_and_reused(tmp_path):
    series = daily_series()
    features, target = make_supervised_frame(series)
    model = fit_model(features, target)
    path = save_model_artifact(
        tmp_path / "ridge.joblib",
        model,
        target_column="demand",
        feature_columns=[],
        enforce_non_negative=True,
    )

    artifact = load_model_artifact(path)
    forecast = forecast_with_model(series, artifact["model"], horizon=2)

    assert len(forecast) == 2
    assert artifact["target_column"] == "demand"
