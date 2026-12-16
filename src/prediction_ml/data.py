"""Tabular loading and deterministic sample data for prediction workflows."""

from __future__ import annotations

from math import isfinite, sin, tau
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar


def read_tabular_file(path: Path) -> pd.DataFrame:
    """Read a local CSV, TSV, JSON records file, JSONL, or first-sheet XLSX table."""
    path = Path(path)
    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            return pd.read_csv(path)
        if suffix in {".tsv", ".tab"}:
            return pd.read_csv(path, sep="\t")
        if suffix == ".json":
            return pd.read_json(path, orient="records")
        if suffix in {".jsonl", ".ndjson"}:
            return pd.read_json(path, orient="records", lines=True)
        if suffix == ".xlsx":
            return pd.read_excel(path, sheet_name=0, engine="openpyxl")
    except ImportError as error:
        raise ValueError(
            "Excel input requires openpyxl; install project dependencies with 'pip install -e .'."
        ) from error
    except pd.errors.EmptyDataError as error:
        raise ValueError(f"Input data file '{path.name}' is empty.") from error
    except (OSError, ValueError, pd.errors.ParserError) as error:
        raise ValueError(f"Could not read {path.name}: {error}") from error

    supported = ".csv, .tsv, .tab, .json, .jsonl, .ndjson, and .xlsx"
    raise ValueError(f"Unsupported input format '{suffix}'. Supported formats: {supported}.")


def load_daily_series(
    path: Path,
    date_column: str = "date",
    target_column: str = "demand",
    *,
    enforce_non_negative: bool = True,
) -> pd.Series:
    """Load a supported table as a sorted, complete daily numeric series."""
    series, _ = load_daily_data(
        path,
        date_column,
        target_column,
        enforce_non_negative=enforce_non_negative,
    )
    return series


def load_daily_data(
    path: Path,
    date_column: str = "date",
    target_column: str = "demand",
    feature_columns: list[str] | None = None,
    *,
    enforce_non_negative: bool = True,
) -> tuple[pd.Series, pd.DataFrame | None]:
    """Load a complete daily target series and optional known historical features."""
    frame = read_tabular_file(path)

    if frame.empty:
        raise ValueError("Input data file is empty.")

    feature_columns = list(feature_columns or [])
    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError("Feature column names must be unique.")
    if date_column == target_column or target_column in feature_columns or date_column in feature_columns:
        raise ValueError("Date, target, and feature columns must have different names.")
    missing_columns = [
        name
        for name in (date_column, target_column, *feature_columns)
        if name not in frame.columns
    ]
    if missing_columns:
        raise ValueError(
            "Input data is missing required column(s): "
            + ", ".join(dict.fromkeys(missing_columns))
        )

    dates = pd.to_datetime(frame[date_column], errors="coerce", utc=True)
    if dates.isna().any():
        raise ValueError(f"Column '{date_column}' contains an invalid date.")
    dates = dates.dt.tz_convert(None).dt.normalize()

    if dates.duplicated().any():
        raise ValueError("Input data contains duplicate dates.")

    values = pd.to_numeric(frame[target_column], errors="coerce")
    if not values.map(isfinite).all():
        raise ValueError(
            f"Column '{target_column}' must contain finite numeric values; blanks are not allowed."
        )
    if enforce_non_negative and (values < 0).any():
        raise ValueError(
            f"Column '{target_column}' must be non-negative for this command."
        )

    series = pd.Series(values.to_numpy(), index=pd.DatetimeIndex(dates), name=target_column)
    series = series.sort_index()
    expected_dates = pd.date_range(series.index[0], series.index[-1], freq="D")
    if not series.index.equals(expected_dates):
        raise ValueError("Dates must form a complete daily sequence without gaps.")

    if not feature_columns:
        return series, None

    features = frame.loc[:, feature_columns].copy()
    for column in feature_columns:
        features[column] = pd.to_numeric(features[column], errors="coerce")
        if not features[column].map(isfinite).all():
            raise ValueError(
                f"Feature column '{column}' must contain finite numeric values; "
                "blanks are not allowed."
            )
    features.index = pd.DatetimeIndex(dates)
    features = features.sort_index()
    return series, features


def load_future_features(
    path: Path,
    date_column: str,
    feature_columns: list[str],
    expected_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Load numeric future feature values and require an exact forecast-date match."""
    frame = read_tabular_file(path)
    if frame.empty:
        raise ValueError("Future feature file is empty.")
    missing = [
        name for name in (date_column, *feature_columns) if name not in frame.columns
    ]
    if missing:
        raise ValueError(
            "Future feature file is missing required column(s): " + ", ".join(missing)
        )
    dates = pd.to_datetime(frame[date_column], errors="coerce", utc=True)
    if dates.isna().any():
        raise ValueError(f"Column '{date_column}' contains an invalid future date.")
    dates = pd.DatetimeIndex(dates.dt.tz_convert(None).dt.normalize())
    if dates.has_duplicates:
        raise ValueError("Future feature file contains duplicate dates.")
    features = frame.loc[:, feature_columns].copy()
    for column in feature_columns:
        features[column] = pd.to_numeric(features[column], errors="coerce")
        if not features[column].map(isfinite).all():
            raise ValueError(
                f"Future feature column '{column}' must contain finite numeric values."
            )
    features.index = dates
    features = features.sort_index()
    if not features.index.equals(expected_dates):
        raise ValueError(
            "Future feature file must contain exactly one row for each forecast date, "
            "with no missing or extra dates."
        )
    return features


def write_sample_csv(path: Path, days: int = 240) -> Path:
    """Write deterministic illustrative daily demand data and return its path."""
    if isinstance(days, bool) or not isinstance(days, int) or days <= 0:
        raise ValueError("days must be a positive integer.")

    dates = pd.date_range("2025-01-01", periods=days, freq="D")
    demand: list[int] = []
    weekday_pattern = (0, 4, 8, 12, 9, 5, -2)
    for step, date in enumerate(dates):
        weekly = weekday_pattern[date.weekday()]
        seasonal = 12 * sin(tau * step / 30)
        promotion = 18 if step % 45 < 3 else 0
        trend = 0.12 * step
        demand.append(max(0, round(80 + trend + weekly + seasonal + promotion)))

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "demand": demand}).to_csv(
        path, index=False
    )
    return path


def write_anomaly_sample_csv(path: Path, days: int = 240) -> Path:
    """Write illustrative daily demand with eight labelled injected anomalies."""
    if isinstance(days, bool) or not isinstance(days, int) or days < 217:
        raise ValueError("days must be an integer of at least 217 to include all labels.")

    dates = pd.date_range("2025-01-01", periods=days, freq="D")
    weekday_pattern = (0, 4, 8, 12, 9, 5, -2)
    values: list[int] = []
    for step, date in enumerate(dates):
        weekly = weekday_pattern[date.weekday()]
        seasonal = 10 * sin(tau * step / 30)
        trend = 0.08 * step
        values.append(max(5, round(90 + trend + weekly + seasonal)))

    anomaly_positions = (55, 78, 101, 124, 147, 170, 193, 216)
    labels = [int(position in anomaly_positions) for position in range(days)]
    for position in anomaly_positions:
        if position < days:
            values[position] += 65 if position in anomaly_positions[::2] else -55
            values[position] = max(0, values[position])

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "demand": values,
            "known_anomaly": labels,
        }
    ).to_csv(path, index=False)
    return path


def write_driver_forecast_samples(
    history_path: Path,
    future_features_path: Path,
    *,
    start: str = "2022-01-01",
    historical_days: int = 1096,
    future_days: int = 14,
) -> tuple[Path, Path]:
    """Write a deterministic illustrative demand history and archived forecast inputs."""
    if historical_days < 59 or future_days < 1:
        raise ValueError("At least 59 historical days and one future day are required.")
    dates = pd.date_range(start, periods=historical_days + future_days, freq="D")
    calendar = USFederalHolidayCalendar().holidays(
        start=dates.min(), end=dates.max()
    ).normalize()
    is_holiday = dates.normalize().isin(calendar).astype(int)
    day_of_year = dates.day_of_year.to_numpy(dtype=float)
    annual_temperature = 15.0 + 11.0 * np.sin(2 * np.pi * (day_of_year - 80) / 365.25)
    forecast_rng = np.random.default_rng(17)
    temperature_forecast = annual_temperature + forecast_rng.normal(0, 2.2, len(dates))
    actual_temperature = temperature_forecast + forecast_rng.normal(0, 2.5, len(dates))
    weekend = dates.day_of_week.to_numpy() >= 5
    seasonal_demand = 4300 + 700 * np.sin(2 * np.pi * (day_of_year - 90) / 365.25)
    weekday_demand = np.where(weekend, -520.0, 260.0)
    demand = (
        seasonal_demand
        + weekday_demand
        + 72.0 * (actual_temperature - 15.0)
        - 650.0 * is_holiday
        + 0.12 * np.arange(len(dates))
        + forecast_rng.normal(0, 65.0, len(dates))
    )
    history_path = Path(history_path)
    future_features_path = Path(future_features_path)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    future_features_path.parent.mkdir(parents=True, exist_ok=True)
    history = pd.DataFrame(
        {
            "date": dates[:historical_days].strftime("%Y-%m-%d"),
            "demand": np.maximum(demand[:historical_days], 0).round(0),
            "weather_forecast_c": temperature_forecast[:historical_days].round(1),
            "holiday": is_holiday[:historical_days],
        }
    )
    future_features = pd.DataFrame(
        {
            "date": dates[historical_days:].strftime("%Y-%m-%d"),
            "weather_forecast_c": temperature_forecast[historical_days:].round(1),
            "holiday": is_holiday[historical_days:],
        }
    )
    history.to_csv(history_path, index=False)
    future_features.to_csv(future_features_path, index=False)
    return history_path, future_features_path
