"""CSV loading and deterministic sample data for daily demand forecasts."""

from __future__ import annotations

from math import isfinite, sin, tau
from pathlib import Path

import pandas as pd


def load_daily_series(
    path: Path,
    date_column: str = "date",
    target_column: str = "demand",
) -> pd.Series:
    """Load a CSV as a sorted, complete, non-negative daily series."""
    try:
        frame = pd.read_csv(path)
    except pd.errors.EmptyDataError as error:
        raise ValueError("Input CSV is empty.") from error
    except OSError as error:
        raise ValueError(f"Could not read input CSV: {error}") from error

    if frame.empty:
        raise ValueError("Input CSV is empty.")

    missing_columns = [
        name for name in (date_column, target_column) if name not in frame.columns
    ]
    if missing_columns:
        raise ValueError(
            "CSV is missing required column(s): " + ", ".join(missing_columns)
        )

    dates = pd.to_datetime(frame[date_column], errors="coerce", utc=True)
    if dates.isna().any():
        raise ValueError(f"Column '{date_column}' contains an invalid date.")
    dates = dates.dt.tz_convert(None).dt.normalize()

    if dates.duplicated().any():
        raise ValueError("CSV contains duplicate dates.")

    values = pd.to_numeric(frame[target_column], errors="coerce")
    if not values.map(isfinite).all():
        raise ValueError(
            f"Column '{target_column}' must contain finite numeric demand values."
        )
    if (values < 0).any():
        raise ValueError(f"Column '{target_column}' must contain non-negative values.")

    series = pd.Series(values.to_numpy(), index=pd.DatetimeIndex(dates), name=target_column)
    series = series.sort_index()
    expected_dates = pd.date_range(series.index[0], series.index[-1], freq="D")
    if not series.index.equals(expected_dates):
        raise ValueError("Dates must form a complete daily sequence without gaps.")

    return series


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
