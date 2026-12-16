import numpy as np
import pandas as pd
import pytest

from prediction_ml.anomalies import detect_anomalies, evaluate_anomalies
from prediction_ml.data import load_daily_series, write_anomaly_sample_csv


def example_series(days=100):
    dates = pd.date_range("2025-01-01", periods=days, freq="D")
    values = [100 + 5 * date.day_of_week for date in dates]
    if days > 56:
        values[56] += 90
    if days > 70:
        values[70] -= 70
    return pd.Series(values, index=dates, name="demand", dtype=float)


def test_seasonal_reference_uses_past_same_weekdays_only():
    series = example_series()
    result = detect_anomalies(series)

    assert np.isnan(result.loc[series.index[20], "seasonal_expected"])
    assert result.loc[series.index[56], "seasonal_expected"] == pytest.approx(
        100 + 5 * series.index[56].day_of_week
    )
    assert bool(result.loc[series.index[56], "seasonal_flag"])
    assert bool(result.loc[series.index[70], "seasonal_flag"])


def test_isolation_forest_is_deterministic_and_outputs_aligned_scores():
    series = example_series()
    first = detect_anomalies(series)
    second = detect_anomalies(series)

    pd.testing.assert_frame_equal(first, second)
    assert first.index.equals(series.index)
    assert first["isolation_flag"].dropna().isin([True, False]).all()
    assert np.isfinite(first["isolation_score"].dropna()).all()


def test_rejects_short_history_and_invalid_contamination():
    with pytest.raises(ValueError, match="35"):
        detect_anomalies(example_series(34))
    with pytest.raises(ValueError, match="contamination"):
        detect_anomalies(example_series(), contamination=0.8)


def test_labelled_evaluation_excludes_warmup_and_reports_both_detectors():
    series = example_series()
    result = detect_anomalies(series)
    labels = pd.Series(False, index=series.index)
    labels.iloc[[56, 70]] = True

    metrics = evaluate_anomalies(result, labels)

    assert metrics["evaluable_rows"] == len(series) - 28
    assert metrics["seasonal"]["recall"] == 1.0
    assert set(metrics) == {"evaluable_rows", "seasonal", "isolation_forest"}


def test_sample_generator_is_repeatable_and_labels_injected_points(tmp_path):
    first = write_anomaly_sample_csv(tmp_path / "first.csv")
    second = write_anomaly_sample_csv(tmp_path / "second.csv")
    frame = pd.read_csv(first)

    pd.testing.assert_frame_equal(frame, pd.read_csv(second))
    assert len(frame) == 240
    assert frame["known_anomaly"].sum() == 8
    assert load_daily_series(first).index.is_monotonic_increasing

