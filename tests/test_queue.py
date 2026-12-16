import numpy as np
import pandas as pd
import pytest

from prediction_ml.queue import (
    load_queue_data,
    make_queue_features,
    run_queue_estimation,
    write_queue_sample_csv,
)


def test_queue_loader_checks_hourly_rows_and_future_target_suffix(tmp_path):
    path = write_queue_sample_csv(tmp_path / "queue.csv", historical_hours=240)
    frame = load_queue_data(path)
    assert frame["avg_wait_minutes"].notna().sum() == 240
    assert frame["avg_wait_minutes"].isna().sum() == 48

    raw = pd.read_csv(path)
    raw.loc[241, "avg_wait_minutes"] = 3
    raw.to_csv(path, index=False)
    with pytest.raises(ValueError, match="after all historical"):
        load_queue_data(path)


def test_queue_loader_rejects_gaps_and_invalid_capacity(tmp_path):
    path = write_queue_sample_csv(tmp_path / "queue.csv", historical_hours=240)
    raw = pd.read_csv(path)
    raw = raw.drop(index=10)
    raw.to_csv(path, index=False)
    with pytest.raises(ValueError, match="hourly sequence"):
        load_queue_data(path)

    path = write_queue_sample_csv(tmp_path / "queue.csv", historical_hours=240)
    raw = pd.read_csv(path)
    raw.loc[0, "capacity_per_hour"] = 0
    raw.to_csv(path, index=False)
    with pytest.raises(ValueError, match="greater than zero"):
        load_queue_data(path)


def test_queue_features_use_only_prior_intervals():
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=4, freq="h", tz="UTC"),
            "arrivals": [10, 20, 30, 40],
            "capacity_per_hour": [10, 10, 10, 10],
            "avg_wait_minutes": [1, 2, 3, np.nan],
        }
    )
    features = make_queue_features(frame)
    assert features.loc[3, "prior_arrivals_mean_3h"] == pytest.approx(20)
    assert features.loc[3, "prior_arrivals_mean_24h"] == pytest.approx(20)
    changed_target = frame.copy()
    changed_target.loc[2, "avg_wait_minutes"] = 999
    pd.testing.assert_frame_equal(features, make_queue_features(changed_target))


def test_queue_model_evaluates_and_scores_future_schedule(tmp_path):
    path = write_queue_sample_csv(tmp_path / "queue.csv")
    data = load_queue_data(path)
    predictions, metrics = run_queue_estimation(data)

    assert len(predictions) == 48
    assert np.isfinite(predictions["estimated_wait_minutes"]).all()
    assert (predictions["estimated_wait_minutes"] >= 0).all()
    assert (predictions["additional_capacity_required"] >= 0).all()
    assert (predictions["capacity_for_target"] >= predictions["capacity_per_hour"]).all()
    assert predictions["target_wait_met"].isin([True, False]).all()
    assert metrics["training_end"] < metrics["holdout_start"]
    assert metrics["model"]["mae"] < metrics["baseline"]["mae"]


def test_queue_sample_is_reproducible(tmp_path):
    first = write_queue_sample_csv(tmp_path / "first.csv", historical_hours=240)
    second = write_queue_sample_csv(tmp_path / "second.csv", historical_hours=240)
    pd.testing.assert_frame_equal(pd.read_csv(first), pd.read_csv(second))
