"""Historical daily demand anomaly detection and labelled evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from prediction_ml.data import read_tabular_file


MIN_ANOMALY_HISTORY = 35
_MIN_SEASONAL_REFERENCES = 4
_SEASONAL_WINDOW_DAYS = 56
_SEASONAL_THRESHOLD = 3.5
_MAD_SCALE = 1.4826
_MAD_FLOOR = 1e-6


def detect_anomalies(
    series: pd.Series,
    contamination: float = 0.03,
) -> pd.DataFrame:
    """Return causal seasonal and Isolation Forest anomaly flags and scores."""
    if isinstance(contamination, bool) or not isinstance(contamination, (int, float)):
        raise ValueError("contamination must be a number greater than 0 and at most 0.5.")
    if not 0 < contamination <= 0.5:
        raise ValueError("contamination must be greater than 0 and at most 0.5.")
    if len(series) < MIN_ANOMALY_HISTORY:
        raise ValueError(
            f"At least {MIN_ANOMALY_HISTORY} daily observations are required for anomaly detection."
        )
    if not isinstance(series.index, pd.DatetimeIndex) or not series.index.is_monotonic_increasing:
        raise ValueError("Demand series must have a sorted daily DatetimeIndex.")
    if series.index.has_duplicates or not series.index.equals(
        pd.date_range(series.index[0], periods=len(series), freq="D")
    ):
        raise ValueError("Demand series must contain a complete daily sequence without duplicates.")
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Demand values must be finite and non-negative.")

    length = len(series)
    expected = np.full(length, np.nan, dtype=float)
    scaled_mad = np.full(length, np.nan, dtype=float)
    deviation = np.full(length, np.nan, dtype=float)
    seasonal_flags = np.full(length, np.nan, dtype=object)

    for position, date in enumerate(series.index):
        start = max(0, position - _SEASONAL_WINDOW_DAYS)
        previous_same_weekday = [
            values[prior]
            for prior in range(start, position)
            if series.index[prior].day_of_week == date.day_of_week
        ][-_SEASONAL_WINDOW_DAYS // 7 :]
        if len(previous_same_weekday) < _MIN_SEASONAL_REFERENCES:
            continue
        reference = np.asarray(previous_same_weekday, dtype=float)
        median = float(np.median(reference))
        mad = float(np.median(np.abs(reference - median)))
        spread = max(_MAD_SCALE * mad, _MAD_FLOOR)
        expected[position] = median
        scaled_mad[position] = spread
        deviation[position] = values[position] - median
        seasonal_flags[position] = bool(abs(deviation[position]) > _SEASONAL_THRESHOLD * spread)

    usable = np.flatnonzero(np.isfinite(expected))
    if usable.size < 2:
        raise ValueError("Not enough observations have a seasonal reference to fit the detector.")
    weekdays = np.asarray(series.index.day_of_week, dtype=float)
    features = np.column_stack(
        [
            values[usable],
            values[np.maximum(usable - 1, 0)],
            values[np.maximum(usable - 7, 0)],
            values[np.maximum(usable - 14, 0)],
            values[np.maximum(usable - 28, 0)],
            weekdays[usable],
            expected[usable],
            deviation[usable],
            scaled_mad[usable],
        ]
    )
    forest = IsolationForest(
        n_estimators=200,
        contamination=float(contamination),
        random_state=42,
    )
    forest.fit(features)
    isolation_flags = np.full(length, np.nan, dtype=object)
    isolation_scores = np.full(length, np.nan, dtype=float)
    isolation_flags[usable] = forest.predict(features) == -1
    # sklearn's decision_function is lower for unusual points; negate it so
    # that larger values consistently mean more unusual in our result file.
    isolation_scores[usable] = -forest.decision_function(features)

    result = pd.DataFrame(
        {
            "demand": values,
            "seasonal_expected": expected,
            "seasonal_deviation": deviation,
            "seasonal_flag": seasonal_flags,
            "isolation_flag": isolation_flags,
            "isolation_score": isolation_scores,
        },
        index=series.index,
    )
    result.index.name = series.index.name or "date"
    return result


def load_binary_labels(
    path: Path,
    series: pd.Series,
    label_column: str,
    date_column: str = "date",
) -> pd.Series:
    """Load and align an explicitly selected 0/1 label column to the series."""
    try:
        frame = read_tabular_file(path)
    except (OSError, pd.errors.EmptyDataError) as error:
        raise ValueError(f"Could not read label column: {error}") from error
    missing = [name for name in (date_column, label_column) if name not in frame.columns]
    if missing:
        raise ValueError("CSV is missing label/date column(s): " + ", ".join(missing))
    dates = pd.to_datetime(frame[date_column], errors="coerce", utc=True)
    if dates.isna().any():
        raise ValueError(f"Column '{date_column}' contains an invalid date.")
    index = pd.DatetimeIndex(dates.dt.tz_convert(None).dt.normalize())
    if index.has_duplicates:
        raise ValueError("CSV contains duplicate dates for labels.")
    labels = pd.to_numeric(frame[label_column], errors="coerce")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError(f"Label column '{label_column}' must contain only 0 or 1.")
    aligned = pd.Series(labels.to_numpy(dtype=int), index=index).reindex(series.index)
    if aligned.isna().any() or len(aligned) != len(series):
        raise ValueError("Label dates must exactly match the demand series.")
    return aligned.astype(bool).rename(label_column)


def evaluate_anomalies(
    results: pd.DataFrame,
    labels: pd.Series,
) -> dict[str, object]:
    """Calculate precision, recall, and F1 on labelled non-warmup dates."""
    if not results.index.equals(labels.index):
        raise ValueError("Anomaly labels must align exactly with result dates.")
    evaluable = results["seasonal_flag"].notna() & results["isolation_flag"].notna()
    actual = labels.loc[evaluable].astype(bool).to_numpy()
    if actual.size == 0:
        raise ValueError("No dates are available for labelled anomaly evaluation.")

    def scores(column: str) -> dict[str, float | int]:
        predicted = results.loc[evaluable, column].astype(bool).to_numpy()
        true_positive = int(np.sum(predicted & actual))
        false_positive = int(np.sum(predicted & ~actual))
        false_negative = int(np.sum(~predicted & actual))
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
        }

    return {
        "evaluable_rows": int(actual.size),
        "seasonal": scores("seasonal_flag"),
        "isolation_forest": scores("isolation_flag"),
    }
