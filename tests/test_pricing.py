import numpy as np
import pandas as pd
import pytest

from prediction_ml.pricing import (
    load_pricing_data,
    make_pricing_features,
    run_pricing_scenarios,
    write_pricing_sample_csv,
)


def test_pricing_loader_validates_history_then_future_suffix(tmp_path):
    path = write_pricing_sample_csv(tmp_path / "prices.csv", historical_days=160, future_days=3)
    frame = load_pricing_data(path)
    assert frame["units_sold"].notna().sum() == 160
    assert frame["units_sold"].isna().sum() == 3

    raw = pd.read_csv(path)
    raw.loc[161, "units_sold"] = 10
    raw.loc[161, "price"] = 10
    raw.to_csv(path, index=False)
    with pytest.raises(ValueError, match="after all historical"):
        load_pricing_data(path)


def test_pricing_features_use_prior_sales_not_future_targets():
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=4, freq="D"),
            "price": [10, 11, 10, np.nan],
            "units_sold": [20, 30, 25, np.nan],
            "unit_cost": [5, 5, 5, 5],
        }
    )
    features = make_pricing_features(frame)
    assert features.loc[3, "prior_units_mean_7d"] == pytest.approx(25)
    assert features.loc[3, "prior_price_mean_28d"] == pytest.approx(10.3333333)
    changed = frame.copy()
    changed.loc[2, "units_sold"] = 2500
    assert features.loc[3, "prior_units_mean_7d"] != make_pricing_features(changed).loc[3, "prior_units_mean_7d"]


def test_pricing_recommendations_obey_price_margin_and_change_limits(tmp_path):
    path = write_pricing_sample_csv(tmp_path / "prices.csv", historical_days=180, future_days=5)
    frame = load_pricing_data(path)
    recommendations, metrics, curve = run_pricing_scenarios(
        frame,
        min_margin_pct=0.2,
        max_change_pct=0.05,
    )
    assert len(recommendations) == 5
    assert recommendations["recommended_price"].between(
        frame.loc[frame["units_sold"].notna(), "price"].min(),
        frame.loc[frame["units_sold"].notna(), "price"].max(),
    ).all()
    assert (
        (recommendations["recommended_price"] - recommendations["unit_cost"])
        / recommendations["recommended_price"]
        >= 0.2 - 1e-9
    ).all()
    prices = [frame.loc[frame["units_sold"].notna(), "price"].iloc[-1], *recommendations["recommended_price"].tolist()]
    assert all(abs(current / previous - 1) <= 0.05 + 1e-9 for previous, current in zip(prices, prices[1:]))
    assert metrics["model"]["mae"] < metrics["seasonal_naive_baseline"]["mae"]
    assert len(curve) == 31


def test_pricing_rejects_conflicting_guardrails(tmp_path):
    path = write_pricing_sample_csv(tmp_path / "prices.csv", historical_days=160, future_days=1)
    frame = load_pricing_data(path)
    with pytest.raises(ValueError, match="do not overlap"):
        run_pricing_scenarios(frame, min_margin_pct=0.9, max_change_pct=0.01)


def test_pricing_sample_is_reproducible(tmp_path):
    first = write_pricing_sample_csv(tmp_path / "first.csv", historical_days=160, future_days=3)
    second = write_pricing_sample_csv(tmp_path / "second.csv", historical_days=160, future_days=3)
    pd.testing.assert_frame_equal(pd.read_csv(first), pd.read_csv(second))
