"""Append-only forecast records with later actual-value reconciliation."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
from uuid import uuid4

import pandas as pd


LOG_COLUMNS = (
    "run_id",
    "created_at_utc",
    "model",
    "target_column",
    "source_file",
    "source_sha256",
    "training_end",
    "forecast_date",
    "prediction",
    "actual",
    "absolute_error",
    "status",
)


def _read_log(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)
    try:
        frame = pd.read_csv(path)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        raise ValueError(f"Could not read prediction log '{path.name}': {error}") from error
    missing = [column for column in LOG_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(
            "Prediction log is missing required columns: " + ", ".join(missing)
        )
    return frame.loc[:, LOG_COLUMNS]


def reconcile_predictions(
    path: Path,
    actuals: pd.Series,
    *,
    target_column: str | None = None,
) -> int:
    """Fill actuals and absolute errors for logged dates now present in history."""
    path = Path(path)
    frame = _read_log(path)
    if frame.empty:
        return 0
    if target_column is not None:
        target_mask = frame["target_column"] == target_column
    else:
        target_mask = pd.Series(True, index=frame.index)
    dates = pd.to_datetime(frame["forecast_date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("Prediction log contains an invalid forecast date.")
    target_values = pd.to_numeric(frame["prediction"], errors="coerce")
    if target_values.isna().any():
        raise ValueError("Prediction log contains a non-numeric prediction.")
    actual_map = actuals.astype(float)
    reconciled = 0
    for index, forecast_date in dates.items():
        if not target_mask.loc[index]:
            continue
        if frame.at[index, "status"] == "validated":
            continue
        timestamp = pd.Timestamp(forecast_date)
        if timestamp not in actual_map.index:
            continue
        actual = float(actual_map.loc[timestamp])
        prediction = float(target_values.loc[index])
        frame.at[index, "actual"] = actual
        frame.at[index, "absolute_error"] = abs(actual - prediction)
        frame.at[index, "status"] = "validated"
        reconciled += 1
    if reconciled:
        _write_log(path, frame)
    return reconciled


def record_forecast(
    path: Path,
    forecast: pd.Series,
    *,
    target_column: str,
    source_file: Path,
    training_end: pd.Timestamp,
    model_name: str,
) -> str:
    """Append each forecast date with run, model, and source-file provenance."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = _read_log(path)
    try:
        source_hash = hashlib.sha256(Path(source_file).read_bytes()).hexdigest()
    except OSError as error:
        raise ValueError(f"Could not hash source file '{source_file.name}': {error}") from error
    run_id = uuid4().hex
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = pd.DataFrame(
        {
            "run_id": run_id,
            "created_at_utc": created,
            "model": model_name,
            "target_column": target_column,
            "source_file": Path(source_file).name,
            "source_sha256": source_hash,
            "training_end": pd.Timestamp(training_end).date().isoformat(),
            "forecast_date": forecast.index.strftime("%Y-%m-%d"),
            "prediction": forecast.to_numpy(dtype=float),
            "actual": pd.NA,
            "absolute_error": pd.NA,
            "status": "pending",
        }
    )
    _write_log(path, pd.concat([frame, rows], ignore_index=True))
    return run_id


def _write_log(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.loc[:, LOG_COLUMNS].to_csv(temporary, index=False)
    temporary.replace(path)
