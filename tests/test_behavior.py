import numpy as np
import pandas as pd
import pytest

from prediction_ml.behavior import (
    build_user_snapshots,
    load_event_log,
    run_behavior_prediction,
    write_behavior_sample_csv,
)


def events_for_snapshot_checks():
    return pd.DataFrame(
        {
            "user_id": ["a", "a", "a", "a", "b"],
            "event_time": pd.to_datetime(
                ["2025-01-01", "2025-01-07", "2025-01-08", "2025-01-14", "2025-01-20"],
                utc=True,
            ),
            "event_date": pd.to_datetime(
                ["2025-01-01", "2025-01-07", "2025-01-08", "2025-01-14", "2025-01-20"]
            ),
        }
    )


def test_snapshots_use_prior_features_and_future_seven_day_label():
    events = events_for_snapshot_checks()
    snapshots = build_user_snapshots(events)
    row = snapshots.loc[
        (snapshots["user_id"] == "a")
        & (snapshots["snapshot_date"] == pd.Timestamp("2025-01-12"))
    ].iloc[0]

    assert row["event_count_7d"] == 2
    assert row["active_days_7d"] == 2
    assert row["days_since_last_activity"] == 4
    assert row["return_7d"] == 1
    current = snapshots.loc[snapshots["snapshot_date"] == pd.Timestamp("2025-01-20")]
    assert current["return_7d"].isna().all()


def test_events_after_snapshot_do_not_change_snapshot_features():
    initial = events_for_snapshot_checks().iloc[:3].copy()
    initial_max = pd.Timestamp("2025-01-08")
    initial_snapshots = build_user_snapshots(initial, observed_through=initial_max)
    with_future = pd.concat([initial, events_for_snapshot_checks().iloc[3:4]], ignore_index=True)
    future_snapshots = build_user_snapshots(
        with_future, observed_through=pd.Timestamp("2025-01-14")
    )
    date = pd.Timestamp("2025-01-05")
    before = initial_snapshots.loc[
        (initial_snapshots["user_id"] == "a")
        & (initial_snapshots["snapshot_date"] == date)
    ].iloc[0]
    after = future_snapshots.loc[
        (future_snapshots["user_id"] == "a")
        & (future_snapshots["snapshot_date"] == date)
    ].iloc[0]
    assert before["event_count_7d"] == after["event_count_7d"]
    assert before["days_since_last_activity"] == after["days_since_last_activity"]


def test_event_loader_rejects_invalid_rows(tmp_path):
    path = tmp_path / "events.csv"
    pd.DataFrame({"user_id": ["  "], "event_time": ["not-a-date"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="user_id"):
        load_event_log(path)

    pd.DataFrame({"user_id": ["a"], "event_time": ["not-a-date"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="event_time"):
        load_event_log(path)


def test_sample_generator_is_reproducible(tmp_path):
    first = write_behavior_sample_csv(tmp_path / "a.csv")
    second = write_behavior_sample_csv(tmp_path / "b.csv")
    pd.testing.assert_frame_equal(pd.read_csv(first), pd.read_csv(second))


def test_behavior_workflow_returns_probabilities_and_chronological_metrics(tmp_path):
    path = write_behavior_sample_csv(tmp_path / "events.csv")
    events = load_event_log(path)
    predictions, metrics = run_behavior_prediction(events)

    assert not predictions.empty
    assert predictions["snapshot_date"].nunique() == 1
    assert predictions["probability_return_7d"].between(0, 1).all()
    assert metrics["training_end"] < metrics["holdout_start"]
    assert metrics["model"]["brier_score"] >= 0
    assert set(metrics["model"]) >= {"precision", "recall", "f1", "roc_auc", "brier_score"}
    assert np.isfinite(predictions["probability_return_7d"]).all()
