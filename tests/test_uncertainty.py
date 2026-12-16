from __future__ import annotations

import pandas as pd
import pytest

from prediction_ml.uncertainty import add_forecast_ranges


def test_ranges_and_stock_recommendation_use_lead_specific_backtest_errors():
    rows = []
    for fold, offset in enumerate((-20, -10, 0, 10, 20), start=1):
        for lead in (1, 2):
            train_end = pd.Timestamp("2025-01-01") + pd.Timedelta(days=fold * 10)
            date = train_end + pd.Timedelta(days=lead)
            rows.append(
                {
                    "fold": fold,
                    "train_end": train_end,
                    "date": date,
                    "actual": 100 + offset,
                    "model_prediction": 100,
                }
            )
    predictions = pd.DataFrame(rows)
    forecast = pd.Series(
        [100.0, 110.0],
        index=pd.date_range("2025-03-01", periods=2),
        name="forecast",
    )

    result = add_forecast_ranges(
        forecast,
        predictions,
        shortage_cost=4,
        excess_cost=1,
    )

    assert result["backtest_error_samples"].tolist() == [5, 5]
    assert (result["lower_80"] <= result["forecast"]).all()
    assert (result["upper_80"] >= result["forecast"]).all()
    assert (result["recommended_quantity"] >= result["forecast"]).all()
    assert result["cost_quantile"].eq(0.8).all()
    low_shortage_cost = add_forecast_ranges(
        forecast,
        predictions,
        shortage_cost=1,
        excess_cost=4,
    )
    assert (result["recommended_quantity"] > low_shortage_cost["recommended_quantity"]).all()


def test_stock_recommendation_rejects_incomplete_or_invalid_costs():
    forecast = pd.Series([5.0], index=pd.to_datetime(["2025-03-01"]))
    backtest = pd.DataFrame(
        {
            "train_end": pd.to_datetime(["2025-01-01"] * 3),
            "date": pd.to_datetime(["2025-01-02"] * 3),
            "actual": [4, 5, 6],
            "model_prediction": [5, 5, 5],
        }
    )
    with pytest.raises(ValueError, match="provided together"):
        add_forecast_ranges(forecast, backtest, shortage_cost=1)
    with pytest.raises(ValueError, match="greater than zero"):
        add_forecast_ranges(forecast, backtest, shortage_cost=0, excess_cost=1)
