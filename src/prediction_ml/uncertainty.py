"""Forecast ranges and cost-based replenishment suggestions from backtest errors."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def add_forecast_ranges(
    forecast: pd.Series,
    fold_predictions: pd.DataFrame,
    *,
    coverage: float = 0.8,
    enforce_non_negative: bool = True,
    shortage_cost: float | None = None,
    excess_cost: float | None = None,
) -> pd.DataFrame:
    """Use lead-specific rolling-holdout errors for ranges and optional stock levels."""
    if not 0 < coverage < 1:
        raise ValueError("coverage must be between 0 and 1.")
    if (shortage_cost is None) != (excess_cost is None):
        raise ValueError("Both shortage_cost and excess_cost must be provided together.")
    if shortage_cost is not None and (
        not np.isfinite(shortage_cost)
        or not np.isfinite(excess_cost)
        or shortage_cost <= 0
        or excess_cost <= 0
    ):
        raise ValueError("Shortage and excess costs must be finite values greater than zero.")
    required = {"train_end", "date", "actual", "model_prediction"}
    if not required.issubset(fold_predictions.columns) or fold_predictions.empty:
        raise ValueError("Backtest predictions are missing the required error history.")

    history = fold_predictions.loc[:, list(required)].copy()
    history["train_end"] = pd.to_datetime(history["train_end"])
    history["date"] = pd.to_datetime(history["date"])
    history["lead_day"] = (history["date"] - history["train_end"]).dt.days
    history["error"] = history["actual"].astype(float) - history[
        "model_prediction"
    ].astype(float)
    alpha = (1.0 - coverage) / 2.0
    critical_fractile = (
        shortage_cost / (shortage_cost + excess_cost)
        if shortage_cost is not None and excess_cost is not None
        else None
    )

    rows: list[dict[str, float | int | pd.Timestamp]] = []
    for lead_day, (date, point) in enumerate(forecast.items(), start=1):
        errors = history.loc[
            history["lead_day"] == lead_day, "error"
        ].to_numpy(dtype=float)
        if errors.size < 3:
            raise ValueError(
                f"At least three backtest errors are required for forecast day {lead_day}."
            )
        lower_offset, upper_offset = np.quantile(errors, [alpha, 1.0 - alpha])
        lower = float(point) + float(lower_offset)
        upper = float(point) + float(upper_offset)
        if enforce_non_negative:
            lower = max(0.0, lower)
            upper = max(0.0, upper)
        row: dict[str, float | int | pd.Timestamp] = {
            "date": pd.Timestamp(date),
            "forecast": float(point),
            "lower_80": lower,
            "upper_80": upper,
            "backtest_error_samples": int(errors.size),
        }
        if critical_fractile is not None:
            scenarios = float(point) + errors
            if enforce_non_negative:
                scenarios = np.maximum(scenarios, 0.0)
            row["recommended_quantity"] = float(
                math.ceil(np.quantile(scenarios, critical_fractile))
            )
            row["cost_quantile"] = float(critical_fractile)
        rows.append(row)
    return pd.DataFrame.from_records(rows)
