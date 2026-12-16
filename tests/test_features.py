from __future__ import annotations

import math

import pandas as pd
import pytest

from prediction_ml.features import make_next_features, make_supervised_frame


def daily_series(days: int = 35) -> pd.Series:
    index = pd.date_range("2025-01-01", periods=days, freq="D")
    return pd.Series(range(days), index=index, name="demand", dtype=float)


def test_make_supervised_frame_builds_lags_and_keeps_target_dates():
    series = daily_series()

    features, target = make_supervised_frame(series)

    first_date = series.index[28]
    assert features.columns.tolist() == [
        "lag_1",
        "lag_7",
        "lag_14",
        "lag_28",
        "change_1",
        "change_2",
        "change_3",
        "change_7",
        "distance_from_mean_7",
        "distance_from_mean_28",
        "day_of_week",
        "day_of_year_sin",
        "day_of_year_cos",
        "month_sin",
        "month_cos",
        "year_end_holiday_period",
    ]
    assert features.index[0] == first_date
    assert features.loc[
        first_date,
        [
            "lag_1", "lag_7", "lag_14", "lag_28", "change_1", "change_2",
            "change_3", "change_7", "distance_from_mean_7",
            "distance_from_mean_28", "day_of_week",
        ],
    ].to_dict() == {
        "lag_1": 27.0,
        "lag_7": 21.0,
        "lag_14": 14.0,
        "lag_28": 0.0,
        "change_1": 1.0,
        "change_2": 2.0,
        "change_3": 3.0,
        "change_7": 7.0,
        "distance_from_mean_7": 3.0,
        "distance_from_mean_28": 13.5,
        "day_of_week": first_date.day_of_week,
    }
    assert features.loc[first_date, "day_of_year_sin"] == pytest.approx(
        math.sin(2 * math.pi * (first_date.day_of_year - 1) / 365)
    )
    assert features.loc[first_date, "day_of_year_cos"] == pytest.approx(
        math.cos(2 * math.pi * (first_date.day_of_year - 1) / 365)
    )
    assert features.loc[first_date, "month_sin"] == pytest.approx(
        math.sin(2 * math.pi * (first_date.month - 1) / 12)
    )
    assert features.loc[first_date, "month_cos"] == pytest.approx(
        math.cos(2 * math.pi * (first_date.month - 1) / 12)
    )
    assert features.loc[first_date, "year_end_holiday_period"] == 0
    assert target.loc[first_date] == 1.0
    assert features.index.equals(target.index)


def test_make_next_features_uses_only_latest_history():
    series = daily_series()

    features = make_next_features(series)

    next_date = series.index[-1] + pd.Timedelta(days=1)
    assert features.index.tolist() == [next_date]
    assert features.columns.tolist() == [
        "lag_1",
        "lag_7",
        "lag_14",
        "lag_28",
        "change_1",
        "change_2",
        "change_3",
        "change_7",
        "distance_from_mean_7",
        "distance_from_mean_28",
        "day_of_week",
        "day_of_year_sin",
        "day_of_year_cos",
        "month_sin",
        "month_cos",
        "year_end_holiday_period",
    ]
    assert features.iloc[0][
        [
            "lag_1", "lag_7", "lag_14", "lag_28", "change_1", "change_2",
            "change_3", "change_7", "distance_from_mean_7",
            "distance_from_mean_28", "day_of_week",
        ]
    ].to_dict() == {
        "lag_1": 34.0,
        "lag_7": 28.0,
        "lag_14": 21.0,
        "lag_28": 7.0,
        "change_1": 1.0,
        "change_2": 2.0,
        "change_3": 3.0,
        "change_7": 7.0,
        "distance_from_mean_7": 3.0,
        "distance_from_mean_28": 13.5,
        "day_of_week": next_date.day_of_week,
    }
    assert features.iloc[0]["day_of_year_sin"] == pytest.approx(
        math.sin(2 * math.pi * (next_date.day_of_year - 1) / 365)
    )
    assert features.iloc[0]["day_of_year_cos"] == pytest.approx(
        math.cos(2 * math.pi * (next_date.day_of_year - 1) / 365)
    )


def test_supervised_frame_includes_aligned_known_features():
    series = daily_series()
    exogenous = pd.DataFrame({"promotion": [index % 2 for index in range(len(series))]}, index=series.index)

    features, target = make_supervised_frame(series, exogenous)

    first_date = series.index[28]
    assert features.loc[first_date, "promotion"] == (first_date.day_of_year - 1) % 2
    assert target.loc[first_date] == 1.0


def test_calendar_features_cover_year_end_and_january_transition():
    history = pd.Series(
        range(28),
        index=pd.date_range("2025-11-03", periods=28, freq="D"),
        dtype=float,
    )
    december = make_next_features(history)
    assert december.index[0] == pd.Timestamp("2025-12-01")
    assert december.iloc[0]["year_end_holiday_period"] == 1

    january_history = pd.Series(
        range(28),
        index=pd.date_range("2025-12-11", periods=28, freq="D"),
        dtype=float,
    )
    january = make_next_features(january_history)
    assert january.index[0] == pd.Timestamp("2026-01-08")
    assert january.iloc[0]["year_end_holiday_period"] == 0
