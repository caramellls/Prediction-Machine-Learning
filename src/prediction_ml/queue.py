"""Aggregate hourly queue waiting-time estimation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor

from prediction_ml.data import read_tabular_file


FEATURE_COLUMNS = (
    "arrivals",
    "capacity_per_hour",
    "utilization",
    "hour_sin",
    "hour_cos",
    "day_of_week",
    "prior_arrivals_mean_3h",
    "prior_arrivals_mean_24h",
    "prior_capacity_mean_24h",
)
MIN_LABELLED_INTERVALS = 100


def load_queue_data(path: Path) -> pd.DataFrame:
    """Load a contiguous hourly history followed by optional unlabeled schedule rows."""
    try:
        frame = read_tabular_file(path)
    except pd.errors.EmptyDataError as error:
        raise ValueError("Queue CSV is empty.") from error
    except OSError as error:
        raise ValueError(f"Could not read queue CSV: {error}") from error
    if frame.empty:
        raise ValueError("Queue CSV is empty.")
    required = ("timestamp", "arrivals", "capacity_per_hour", "avg_wait_minutes")
    missing_columns = [column for column in required if column not in frame.columns]
    if missing_columns:
        raise ValueError("Queue CSV is missing required column(s): " + ", ".join(missing_columns))

    timestamps = pd.to_datetime(frame["timestamp"], errors="coerce", utc=True)
    if timestamps.isna().any():
        raise ValueError("Column 'timestamp' contains an invalid timestamp.")
    arrivals = pd.to_numeric(frame["arrivals"], errors="coerce")
    capacity = pd.to_numeric(frame["capacity_per_hour"], errors="coerce")
    if not np.isfinite(arrivals.to_numpy(dtype=float)).all() or (arrivals < 0).any():
        raise ValueError("Column 'arrivals' must contain finite non-negative values.")
    if not np.isfinite(capacity.to_numpy(dtype=float)).all() or (capacity <= 0).any():
        raise ValueError("Column 'capacity_per_hour' must contain finite values greater than zero.")

    raw_wait = frame["avg_wait_minutes"]
    blank_wait = raw_wait.isna() | raw_wait.astype(str).str.strip().eq("")
    wait = pd.to_numeric(raw_wait, errors="coerce")
    invalid_wait = wait.isna() & ~blank_wait
    if invalid_wait.any():
        raise ValueError("Column 'avg_wait_minutes' must contain numeric values or blanks for future rows.")
    labelled_wait = wait.loc[~blank_wait]
    if not np.isfinite(labelled_wait.to_numpy(dtype=float)).all() or (labelled_wait < 0).any():
        raise ValueError("Column 'avg_wait_minutes' must contain finite non-negative values.")

    result = pd.DataFrame(
        {
            "timestamp": timestamps,
            "arrivals": arrivals.to_numpy(dtype=float),
            "capacity_per_hour": capacity.to_numpy(dtype=float),
            "avg_wait_minutes": wait.to_numpy(dtype=float),
        }
    ).sort_values("timestamp").reset_index(drop=True)
    if result["timestamp"].duplicated().any():
        raise ValueError("Queue CSV contains duplicate timestamps.")
    expected = pd.date_range(
        result["timestamp"].iloc[0], periods=len(result), freq="h", tz="UTC"
    )
    if not result["timestamp"].equals(pd.Series(expected, name="timestamp")):
        raise ValueError("Timestamps must form a complete hourly sequence without gaps.")
    missing_target = result["avg_wait_minutes"].isna().to_numpy()
    if missing_target.any() and not missing_target[np.flatnonzero(missing_target)[0] :].all():
        raise ValueError("Unlabeled schedule rows must appear only after all historical rows.")
    if not (~missing_target).any():
        raise ValueError("Queue CSV must contain historical average wait values for training.")
    return result


def make_queue_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Build queue context from schedule data and strictly prior intervals."""
    timestamps = pd.to_datetime(frame["timestamp"], utc=True)
    arrivals = frame["arrivals"].to_numpy(dtype=float)
    capacities = frame["capacity_per_hour"].to_numpy(dtype=float)
    records: list[dict[str, float]] = []
    for position, timestamp in enumerate(timestamps):
        prior_arrivals = arrivals[max(0, position - 24) : position]
        prior_capacity = capacities[max(0, position - 24) : position]
        recent_arrivals = prior_arrivals[-3:]
        hour = float(timestamp.hour)
        records.append(
            {
                "arrivals": float(arrivals[position]),
                "capacity_per_hour": float(capacities[position]),
                "utilization": float(arrivals[position] / capacities[position]),
                "hour_sin": float(np.sin(2 * np.pi * hour / 24)),
                "hour_cos": float(np.cos(2 * np.pi * hour / 24)),
                "day_of_week": float(timestamp.day_of_week),
                "prior_arrivals_mean_3h": float(np.mean(recent_arrivals)) if recent_arrivals.size else 0.0,
                "prior_arrivals_mean_24h": float(np.mean(prior_arrivals)) if prior_arrivals.size else 0.0,
                "prior_capacity_mean_24h": float(np.mean(prior_capacity)) if prior_capacity.size else 0.0,
            }
        )
    return pd.DataFrame.from_records(records, columns=FEATURE_COLUMNS, index=frame.index)


def _new_regressor() -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=1,
    )


def _regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    errors = predicted - actual
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
    }


def run_queue_estimation(
    frame: pd.DataFrame,
    target_wait_minutes: float = 10.0,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Evaluate on a later time block, fit all history, and score future schedule rows."""
    if "avg_wait_minutes" not in frame or "timestamp" not in frame:
        raise ValueError("Queue data must be loaded with load_queue_data first.")
    if (
        isinstance(target_wait_minutes, bool)
        or not isinstance(target_wait_minutes, (int, float))
        or not np.isfinite(target_wait_minutes)
        or target_wait_minutes < 0
    ):
        raise ValueError("target_wait_minutes must be finite and non-negative.")
    labels = frame["avg_wait_minutes"].notna()
    observed_count = int(labels.sum())
    if observed_count < MIN_LABELLED_INTERVALS:
        raise ValueError(
            f"At least {MIN_LABELLED_INTERVALS} historical intervals are required; found {observed_count}."
        )
    future = frame.loc[~labels].copy()
    if future.empty:
        raise ValueError("Add future schedule rows with blank avg_wait_minutes to receive estimates.")

    observed = frame.loc[labels].copy()
    holdout_count = max(24, int(np.ceil(len(observed) * 0.2)))
    holdout_start_position = len(observed) - holdout_count
    if holdout_start_position < MIN_LABELLED_INTERVALS:
        raise ValueError("Not enough historical intervals for training and chronological evaluation.")
    training = observed.iloc[:holdout_start_position]
    holdout = observed.iloc[holdout_start_position:]
    all_features = make_queue_features(frame)
    x_train = all_features.loc[training.index]
    x_holdout = all_features.loc[holdout.index]
    y_train = training["avg_wait_minutes"].to_numpy(dtype=float)
    y_holdout = holdout["avg_wait_minutes"].to_numpy(dtype=float)

    model = _new_regressor().fit(x_train, y_train)
    baseline = DummyRegressor(strategy="median").fit(x_train, y_train)
    model_metrics = _regression_metrics(y_holdout, model.predict(x_holdout))
    baseline_metrics = _regression_metrics(y_holdout, baseline.predict(x_holdout))

    final_model = _new_regressor().fit(all_features.loc[observed.index], observed["avg_wait_minutes"])
    estimates = np.maximum(final_model.predict(all_features.loc[future.index]), 0)
    predictions = future.loc[:, ["timestamp", "arrivals", "capacity_per_hour"]].copy()
    predictions["estimated_wait_minutes"] = estimates
    predictions["estimated_wait_minutes"] = predictions["estimated_wait_minutes"].round(2)
    observed_max_capacity = float(observed["capacity_per_hour"].max())
    required_capacities: list[float] = []
    additional_capacities: list[float] = []
    target_met: list[bool] = []
    for offset, (row, estimated_wait) in enumerate(zip(future.itertuples(index=False), estimates)):
        planned_capacity = float(row.capacity_per_hour)
        if planned_capacity > observed_max_capacity:
            raise ValueError(
                "Future schedule capacity exceeds the historical range; add representative history before estimating capacity."
            )
        if estimated_wait <= target_wait_minutes:
            required_capacity = planned_capacity
            met = True
        else:
            first_candidate = int(np.ceil(planned_capacity))
            last_candidate = int(np.floor(observed_max_capacity))
            candidate_capacities = list(range(first_candidate, last_candidate + 1))
            future_index = future.index[offset]
            frame_position = frame.index.get_loc(future_index)
            prior_arrivals = frame["arrivals"].iloc[max(0, frame_position - 24) : frame_position].to_numpy(dtype=float)
            prior_capacities = frame["capacity_per_hour"].iloc[max(0, frame_position - 24) : frame_position].to_numpy(dtype=float)
            candidate_features = pd.DataFrame(
                [
                    {
                        "arrivals": float(row.arrivals),
                        "capacity_per_hour": float(candidate_capacity),
                        "utilization": float(row.arrivals) / candidate_capacity,
                        "hour_sin": float(np.sin(2 * np.pi * row.timestamp.hour / 24)),
                        "hour_cos": float(np.cos(2 * np.pi * row.timestamp.hour / 24)),
                        "day_of_week": float(row.timestamp.day_of_week),
                        "prior_arrivals_mean_3h": float(np.mean(prior_arrivals[-3:])) if prior_arrivals.size else 0.0,
                        "prior_arrivals_mean_24h": float(np.mean(prior_arrivals)) if prior_arrivals.size else 0.0,
                        "prior_capacity_mean_24h": float(np.mean(prior_capacities)) if prior_capacities.size else 0.0,
                    }
                    for candidate_capacity in candidate_capacities
                ],
                columns=FEATURE_COLUMNS,
            )
            if candidate_capacities:
                capacity_waits = np.maximum(final_model.predict(candidate_features), 0)
                feasible = np.flatnonzero(capacity_waits <= target_wait_minutes)
            else:
                feasible = np.array([], dtype=int)
            if feasible.size:
                required_capacity = float(candidate_capacities[int(feasible[0])])
                met = True
            else:
                required_capacity = max(planned_capacity, observed_max_capacity)
                met = False
        required_capacities.append(required_capacity)
        additional_capacities.append(max(0.0, required_capacity - planned_capacity))
        target_met.append(met)
    predictions["capacity_for_target"] = required_capacities
    predictions["additional_capacity_required"] = additional_capacities
    predictions["target_wait_met"] = target_met
    metrics: dict[str, object] = {
        "target": "Average queue waiting time in minutes for one hourly interval.",
        "historical_intervals": int(len(observed)),
        "future_intervals": int(len(future)),
        "target_wait_minutes": float(target_wait_minutes),
        "training_intervals": int(len(training)),
        "holdout_intervals": int(len(holdout)),
        "training_end": training["timestamp"].iloc[-1].isoformat(),
        "holdout_start": holdout["timestamp"].iloc[0].isoformat(),
        "holdout_end": holdout["timestamp"].iloc[-1].isoformat(),
        "model": model_metrics,
        "baseline": baseline_metrics,
        "limitations": "Future arrivals and capacity are supplied by the user; estimates are not staffing guarantees.",
    }
    return predictions.reset_index(drop=True), metrics


def write_queue_sample_csv(
    path: Path,
    historical_hours: int = 1200,
    future_hours: int = 48,
) -> Path:
    """Write deterministic synthetic hourly history and a future schedule."""
    if isinstance(historical_hours, bool) or not isinstance(historical_hours, int) or historical_hours < MIN_LABELLED_INTERVALS:
        raise ValueError(f"historical_hours must be an integer of at least {MIN_LABELLED_INTERVALS}.")
    if isinstance(future_hours, bool) or not isinstance(future_hours, int) or future_hours <= 0:
        raise ValueError("future_hours must be a positive integer.")
    rng = np.random.default_rng(42)
    total_hours = historical_hours + future_hours
    timestamps = pd.date_range("2025-01-01", periods=total_hours, freq="h", tz="UTC")
    arrivals: list[int] = []
    capacities: list[int] = []
    waits: list[float | str] = []
    for position, timestamp in enumerate(timestamps):
        hour = timestamp.hour
        weekday = timestamp.day_of_week
        daytime_capacity = 5 if 8 <= hour <= 19 else 0
        capacity = max(3, 7 + daytime_capacity + (2 if weekday < 5 else -1))
        peak = 1.5 if 10 <= hour <= 14 else 1.0
        weekly = 1.18 if weekday < 5 else 0.82
        demand_level = capacity * (0.47 + 0.15 * np.sin(2 * np.pi * (hour - 6) / 24))
        arrivals_value = max(
            0,
            round(demand_level * peak * weekly + rng.normal(0, 2.0)),
        )
        utilization = arrivals_value / capacity
        wait_value = max(
            0,
            1.2 + 55 * max(0, utilization - 0.62) ** 1.5 + 3 * utilization + rng.normal(0, 1.1),
        )
        arrivals.append(int(arrivals_value))
        capacities.append(int(capacity))
        waits.append(round(float(wait_value), 2) if position < historical_hours else "")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "timestamp": timestamps.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "arrivals": arrivals,
            "capacity_per_hour": capacities,
            "avg_wait_minutes": waits,
        }
    ).to_csv(path, index=False)
    return path
