"""Local user return prediction from pseudonymous activity event logs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from prediction_ml.data import read_tabular_file


FEATURE_COLUMNS = (
    "days_since_last_activity",
    "event_count_7d",
    "active_days_7d",
    "event_count_30d",
    "active_days_30d",
    "event_count_90d",
    "active_days_90d",
    "snapshot_day_of_week",
)
TARGET_COLUMN = "return_7d"
MIN_LABELLED_DATES = 12


def load_event_log(path: Path) -> pd.DataFrame:
    """Load an event CSV with pseudonymous IDs and UTC-normalized event dates."""
    try:
        frame = read_tabular_file(path)
    except pd.errors.EmptyDataError as error:
        raise ValueError("Event CSV is empty.") from error
    except OSError as error:
        raise ValueError(f"Could not read event CSV: {error}") from error
    if frame.empty:
        raise ValueError("Event CSV is empty.")
    missing = [column for column in ("user_id", "event_time") if column not in frame]
    if missing:
        raise ValueError("Event CSV is missing required column(s): " + ", ".join(missing))
    if frame["user_id"].isna().any():
        raise ValueError("Column 'user_id' contains an empty ID.")
    user_ids = frame["user_id"].astype(str).str.strip()
    if user_ids.eq("").any():
        raise ValueError("Column 'user_id' contains an empty ID.")
    timestamps = pd.to_datetime(frame["event_time"], errors="coerce", utc=True)
    if timestamps.isna().any():
        raise ValueError("Column 'event_time' contains an invalid timestamp.")
    result = pd.DataFrame(
        {
            "user_id": user_ids.to_numpy(),
            "event_time": timestamps,
            "event_date": timestamps.dt.tz_convert(None).dt.normalize(),
        }
    )
    return result.sort_values(["event_date", "user_id", "event_time"]).reset_index(drop=True)


def build_user_snapshots(
    events: pd.DataFrame,
    observed_through: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Build weekly user features and return labels when seven-day outcomes exist."""
    required = {"user_id", "event_date"}
    if not required.issubset(events.columns) or events.empty:
        raise ValueError("At least one event with user_id and event_date is required.")
    clean = events.loc[:, ["user_id", "event_date"]].copy()
    clean["user_id"] = clean["user_id"].astype(str).str.strip()
    clean["event_date"] = pd.to_datetime(clean["event_date"], errors="coerce").dt.normalize()
    if clean["user_id"].eq("").any() or clean["event_date"].isna().any():
        raise ValueError("Events must have non-empty user IDs and valid event dates.")
    max_event_date = clean["event_date"].max()
    observed_date = pd.Timestamp(observed_through).normalize() if observed_through is not None else max_event_date
    if observed_date < max_event_date:
        raise ValueError("observed_through cannot be earlier than an event date.")

    snapshot_dates = list(
        pd.date_range(clean["event_date"].min(), observed_date, freq="W-SUN")
    )
    if not snapshot_dates or snapshot_dates[-1] != observed_date:
        snapshot_dates.append(observed_date)

    records: list[dict[str, object]] = []
    clean = clean.sort_values(["user_id", "event_date"])
    grouped = {user_id: group["event_date"].to_numpy(dtype="datetime64[ns]") for user_id, group in clean.groupby("user_id", sort=False)}
    observed_arrays = {
        user_id: dates[dates <= np.datetime64(observed_date)]
        for user_id, dates in grouped.items()
    }

    for snapshot in sorted(set(pd.Timestamp(date).normalize() for date in snapshot_dates)):
        snapshot_np = np.datetime64(snapshot)
        start_7 = np.datetime64(snapshot - pd.Timedelta(days=6))
        start_30 = np.datetime64(snapshot - pd.Timedelta(days=29))
        start_90 = np.datetime64(snapshot - pd.Timedelta(days=89))
        label_end = np.datetime64(snapshot + pd.Timedelta(days=7))
        label_known = snapshot + pd.Timedelta(days=7) <= observed_date
        for user_id, all_dates in observed_arrays.items():
            prior_90 = all_dates[(all_dates >= start_90) & (all_dates <= snapshot_np)]
            if prior_90.size == 0:
                continue
            prior_7 = all_dates[(all_dates >= start_7) & (all_dates <= snapshot_np)]
            prior_30 = all_dates[(all_dates >= start_30) & (all_dates <= snapshot_np)]
            last_activity = pd.Timestamp(prior_90[-1])
            record: dict[str, object] = {
                "user_id": user_id,
                "snapshot_date": snapshot,
                "days_since_last_activity": int((snapshot - last_activity).days),
                "event_count_7d": int(prior_7.size),
                "active_days_7d": int(np.unique(prior_7).size),
                "event_count_30d": int(prior_30.size),
                "active_days_30d": int(np.unique(prior_30).size),
                "event_count_90d": int(prior_90.size),
                "active_days_90d": int(np.unique(prior_90).size),
                "snapshot_day_of_week": int(snapshot.day_of_week),
                TARGET_COLUMN: np.nan,
            }
            if label_known:
                future = all_dates[(all_dates > snapshot_np) & (all_dates <= label_end)]
                record[TARGET_COLUMN] = int(future.size > 0)
            records.append(record)

    if not records:
        raise ValueError("No user snapshots could be built from the event history.")
    return pd.DataFrame.from_records(records).sort_values(
        ["snapshot_date", "user_id"]
    ).reset_index(drop=True)


def _new_classifier() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=1,
    )


def _positive_probability(model: object, features: pd.DataFrame) -> np.ndarray:
    classes = list(model.classes_)
    if 1 not in classes:
        return np.zeros(len(features), dtype=float)
    return model.predict_proba(features)[:, classes.index(1)]


def _classification_metrics(
    truth: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | int | None]:
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")
    predicted = probabilities >= threshold
    true_positive = int(np.sum(predicted & truth))
    false_positive = int(np.sum(predicted & ~truth))
    false_negative = int(np.sum(~predicted & truth))
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    auc = float(roc_auc_score(truth, probabilities)) if np.unique(truth).size == 2 else None
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": auc,
        "brier_score": float(np.mean((probabilities - truth.astype(float)) ** 2)),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "predicted_positive": int(predicted.sum()),
        "actual_positive": int(truth.sum()),
    }


def run_behavior_prediction(
    events: pd.DataFrame,
    *,
    threshold: float = 0.25,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Evaluate a time holdout and score latest users at the selected cutoff."""
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")
    snapshots = build_user_snapshots(events)
    labelled = snapshots.loc[snapshots[TARGET_COLUMN].notna()].copy()
    dates = sorted(labelled["snapshot_date"].unique())
    if len(dates) < MIN_LABELLED_DATES:
        raise ValueError(
            f"At least {MIN_LABELLED_DATES} labelled snapshot dates are required; found {len(dates)}."
        )
    holdout_date_count = max(2, int(np.ceil(len(dates) * 0.2)))
    holdout_start = pd.Timestamp(dates[-holdout_date_count])
    training = labelled.loc[labelled["snapshot_date"] < holdout_start]
    holdout = labelled.loc[labelled["snapshot_date"] >= holdout_start]
    y_train = training[TARGET_COLUMN].astype(int).to_numpy()
    y_holdout = holdout[TARGET_COLUMN].astype(int).to_numpy()
    if np.unique(y_train).size < 2:
        raise ValueError("Training history must contain both return and non-return examples.")
    if training.empty or holdout.empty:
        raise ValueError("Not enough labelled snapshots for chronological evaluation.")

    x_train = training.loc[:, FEATURE_COLUMNS]
    x_holdout = holdout.loc[:, FEATURE_COLUMNS]
    evaluation_model = _new_classifier().fit(x_train, y_train)
    baseline = DummyClassifier(strategy="prior").fit(x_train, y_train)
    model_metrics = _classification_metrics(
        y_holdout,
        _positive_probability(evaluation_model, x_holdout),
        threshold,
    )
    baseline_metrics = _classification_metrics(
        y_holdout,
        _positive_probability(baseline, x_holdout),
        threshold,
    )

    all_labels = labelled[TARGET_COLUMN].astype(int).to_numpy()
    if np.unique(all_labels).size < 2:
        raise ValueError("Full history must contain both return and non-return examples.")
    final_model = _new_classifier().fit(labelled.loc[:, FEATURE_COLUMNS], all_labels)
    latest_date = snapshots["snapshot_date"].max()
    current = snapshots.loc[snapshots["snapshot_date"] == latest_date].copy()
    current["probability_return_7d"] = _positive_probability(
        final_model,
        current.loc[:, FEATURE_COLUMNS],
    )
    current["predicted_return_7d"] = current["probability_return_7d"] >= threshold
    predictions = current.loc[
        :,
        [
            "snapshot_date", "user_id", *FEATURE_COLUMNS,
            "probability_return_7d", "predicted_return_7d",
        ],
    ].reset_index(drop=True)
    metrics: dict[str, object] = {
        "target": "At least one recorded activity in the next seven calendar days.",
        "labelled_rows": int(len(labelled)),
        "labelled_snapshot_dates": int(len(dates)),
        "training_rows": int(len(training)),
        "holdout_rows": int(len(holdout)),
        "training_end": pd.Timestamp(training["snapshot_date"].max()).date().isoformat(),
        "holdout_start": holdout_start.date().isoformat(),
        "holdout_end": pd.Timestamp(holdout["snapshot_date"].max()).date().isoformat(),
        "holdout_return_rate": float(y_holdout.mean()),
        "decision_threshold": threshold,
        "model": model_metrics,
        "baseline": baseline_metrics,
        "latest_snapshot_date": pd.Timestamp(latest_date).date().isoformat(),
        "latest_snapshot_users": int(len(predictions)),
        "latest_snapshot_predicted_returns": int(current["predicted_return_7d"].sum()),
        "probability_note": "Estimated model scores; probabilities are not calibrated guarantees.",
        "data_note": (
            "Metrics describe only the supplied dataset and time holdout. Synthetic "
            "examples do not establish performance on real users."
        ),
    }
    return predictions, metrics


def write_behavior_sample_csv(path: Path, days: int = 210, users: int = 160) -> Path:
    """Write deterministic synthetic activity events for an end-to-end demo."""
    if isinstance(days, bool) or not isinstance(days, int) or days < 140:
        raise ValueError("days must be an integer of at least 140.")
    if isinstance(users, bool) or not isinstance(users, int) or users < 20:
        raise ValueError("users must be an integer of at least 20.")
    rng = np.random.default_rng(42)
    start = pd.Timestamp("2025-01-01")
    dates = pd.date_range(start, periods=days, freq="D")
    engagement = rng.beta(1.8, 2.6, size=users)
    records: list[dict[str, str]] = []
    for day_number, date in enumerate(dates):
        weekly_adjustment = 0.85 if date.day_of_week >= 5 else 1.0
        for user_number, propensity in enumerate(engagement):
            probability = (0.02 + 0.34 * propensity) * weekly_adjustment
            if rng.random() < probability:
                event_count = 1 + int(rng.random() < 0.20)
                for event_number in range(event_count):
                    hour = int(rng.integers(7, 23))
                    minute = int(rng.integers(0, 60))
                    records.append(
                        {
                            "user_id": f"user-{user_number + 1:04d}",
                            "event_time": (
                                date + pd.Timedelta(hours=hour, minutes=minute)
                            ).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        }
                    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(path, index=False)
    return path
