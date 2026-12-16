"""Constrained historical demand and price scenario modeling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from prediction_ml.data import read_tabular_file


FEATURE_COLUMNS = (
    "price",
    "unit_cost",
    "price_vs_recent",
    "day_of_week",
    "year_sin",
    "year_cos",
    "prior_units_mean_7d",
    "prior_units_mean_28d",
    "prior_price_mean_28d",
)
MIN_HISTORICAL_DAYS = 150


def load_pricing_data(path: Path) -> pd.DataFrame:
    """Load daily history followed by blank-price/blank-sales future rows."""
    try:
        frame = read_tabular_file(path)
    except pd.errors.EmptyDataError as error:
        raise ValueError("Pricing CSV is empty.") from error
    except OSError as error:
        raise ValueError(f"Could not read pricing CSV: {error}") from error
    if frame.empty:
        raise ValueError("Pricing CSV is empty.")
    required = ("date", "price", "units_sold", "unit_cost")
    missing_columns = [column for column in required if column not in frame.columns]
    if missing_columns:
        raise ValueError("Pricing CSV is missing required column(s): " + ", ".join(missing_columns))

    dates = pd.to_datetime(frame["date"], errors="coerce", utc=True)
    if dates.isna().any():
        raise ValueError("Column 'date' contains an invalid date.")
    prices_raw = frame["price"]
    units_raw = frame["units_sold"]
    prices_blank = prices_raw.isna() | prices_raw.astype(str).str.strip().eq("")
    units_blank = units_raw.isna() | units_raw.astype(str).str.strip().eq("")
    prices = pd.to_numeric(prices_raw, errors="coerce")
    units = pd.to_numeric(units_raw, errors="coerce")
    costs = pd.to_numeric(frame["unit_cost"], errors="coerce")
    if ((prices_blank != units_blank)).any():
        raise ValueError("Future rows must leave both 'price' and 'units_sold' blank.")
    if (prices.isna() & ~prices_blank).any() or (units.isna() & ~units_blank).any():
        raise ValueError("Historical price and units_sold values must be numeric.")
    if not np.isfinite(costs.to_numpy(dtype=float)).all() or (costs < 0).any():
        raise ValueError("Column 'unit_cost' must contain finite non-negative values on all dates.")
    labelled_prices = prices.loc[~prices_blank]
    labelled_units = units.loc[~units_blank]
    if not np.isfinite(labelled_prices.to_numpy(dtype=float)).all() or (labelled_prices <= 0).any():
        raise ValueError("Historical 'price' values must be finite and greater than zero.")
    if not np.isfinite(labelled_units.to_numpy(dtype=float)).all() or (labelled_units < 0).any():
        raise ValueError("Historical 'units_sold' values must be finite and non-negative.")

    result = pd.DataFrame(
        {
            "date": dates.dt.tz_convert(None).dt.normalize(),
            "price": prices.to_numpy(dtype=float),
            "units_sold": units.to_numpy(dtype=float),
            "unit_cost": costs.to_numpy(dtype=float),
        }
    ).sort_values("date").reset_index(drop=True)
    if result["date"].duplicated().any():
        raise ValueError("Pricing CSV contains duplicate dates.")
    expected = pd.date_range(result["date"].iloc[0], result["date"].iloc[-1], freq="D")
    if not result["date"].equals(pd.Series(expected, name="date")):
        raise ValueError("Dates must form a complete daily sequence without gaps.")
    future = result["price"].isna().to_numpy()
    if future.any() and not future[np.flatnonzero(future)[0] :].all():
        raise ValueError("Future schedule rows must appear only after all historical rows.")
    if not (~future).any():
        raise ValueError("Pricing CSV must contain historical prices and sales for training.")
    if (result.loc[~future, "units_sold"].isna()).any():
        raise ValueError("Historical rows must have both price and units_sold values.")
    return result


def _feature_row(
    date: pd.Timestamp,
    price: float,
    unit_cost: float,
    prior_prices: list[float],
    prior_units: list[float],
) -> dict[str, float]:
    prior_prices_28 = prior_prices[-28:]
    recent_price = float(np.mean(prior_prices_28)) if prior_prices_28 else price
    prior_units_7 = prior_units[-7:]
    prior_units_28 = prior_units[-28:]
    day_of_year = date.day_of_year
    return {
        "price": price,
        "unit_cost": unit_cost,
        "price_vs_recent": price / recent_price if recent_price > 0 else 1.0,
        "day_of_week": float(date.day_of_week),
        "year_sin": float(np.sin(2 * np.pi * day_of_year / 365.25)),
        "year_cos": float(np.cos(2 * np.pi * day_of_year / 365.25)),
        "prior_units_mean_7d": float(np.mean(prior_units_7)) if prior_units_7 else 0.0,
        "prior_units_mean_28d": float(np.mean(prior_units_28)) if prior_units_28 else 0.0,
        "prior_price_mean_28d": recent_price,
    }


def make_pricing_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create aligned historical features from current price and prior daily sales."""
    required = {"date", "price", "units_sold", "unit_cost"}
    if not required.issubset(frame.columns):
        raise ValueError("Pricing rows need date, price, units_sold, and unit_cost columns.")
    prices_history: list[float] = []
    units_history: list[float] = []
    records: list[dict[str, float]] = []
    for row in frame.itertuples(index=False):
        price = float(row.price) if pd.notna(row.price) else (prices_history[-1] if prices_history else 1.0)
        records.append(
            _feature_row(
                pd.Timestamp(row.date),
                price,
                float(row.unit_cost),
                prices_history,
                units_history,
            )
        )
        if pd.notna(row.price) and pd.notna(row.units_sold):
            prices_history.append(float(row.price))
            units_history.append(float(row.units_sold))
    return pd.DataFrame.from_records(records, columns=FEATURE_COLUMNS, index=frame.index)


def _new_regressor() -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=1,
    )


def _regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    errors = predicted - actual
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
    }


def run_pricing_scenarios(
    frame: pd.DataFrame,
    min_price: float | None = None,
    max_price: float | None = None,
    min_margin_pct: float = 0.0,
    max_change_pct: float = 0.1,
) -> tuple[pd.DataFrame, dict[str, object], pd.DataFrame]:
    """Evaluate conditional sales demand and choose constrained future prices."""
    for name, value in (("min_margin_pct", min_margin_pct), ("max_change_pct", max_change_pct)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"{name} must be a finite number.")
    if not 0 <= min_margin_pct < 1:
        raise ValueError("min_margin_pct must be at least 0 and less than 1.")
    if not 0 <= max_change_pct <= 0.5:
        raise ValueError("max_change_pct must be between 0 and 0.5.")
    if min_price is not None and (not np.isfinite(min_price) or min_price <= 0):
        raise ValueError("min_price must be finite and greater than zero.")
    if max_price is not None and (not np.isfinite(max_price) or max_price <= 0):
        raise ValueError("max_price must be finite and greater than zero.")
    if min_price is not None and max_price is not None and min_price > max_price:
        raise ValueError("min_price cannot exceed max_price.")

    observed_mask = frame["units_sold"].notna() & frame["price"].notna()
    observed = frame.loc[observed_mask].copy().reset_index(drop=True)
    future = frame.loc[~observed_mask].copy().reset_index(drop=True)
    if len(observed) < MIN_HISTORICAL_DAYS:
        raise ValueError(
            f"At least {MIN_HISTORICAL_DAYS} historical days are required; found {len(observed)}."
        )
    historical_min = float(observed["price"].min())
    historical_max = float(observed["price"].max())
    if observed["price"].nunique() < 3:
        raise ValueError("At least three distinct historical prices are required to model price response.")
    if future.empty:
        raise ValueError("Add future rows with blank price and units_sold to receive recommendations.")
    requested_min = historical_min if min_price is None else max(historical_min, float(min_price))
    requested_max = historical_max if max_price is None else min(historical_max, float(max_price))
    if requested_min > requested_max:
        raise ValueError("Requested price bounds do not overlap the observed historical price range.")

    features = make_pricing_features(observed)
    holdout_count = max(14, int(np.ceil(len(observed) * 0.2)))
    split = len(observed) - holdout_count
    if split < 100:
        raise ValueError("Not enough historical days for training and chronological evaluation.")
    x_train = features.iloc[:split].loc[:, FEATURE_COLUMNS]
    x_holdout = features.iloc[split:].loc[:, FEATURE_COLUMNS]
    y_train = observed["units_sold"].iloc[:split].to_numpy(dtype=float)
    y_holdout = observed["units_sold"].iloc[split:].to_numpy(dtype=float)

    validation_model = _new_regressor().fit(x_train, y_train)
    model_holdout_prediction = np.maximum(validation_model.predict(x_holdout), 0)
    seasonal_naive = observed["units_sold"].iloc[split - 7 : len(observed) - 7].to_numpy(dtype=float)
    model_metrics = _regression_metrics(y_holdout, model_holdout_prediction)
    baseline_metrics = _regression_metrics(y_holdout, seasonal_naive)

    final_model = _new_regressor().fit(features.loc[:, FEATURE_COLUMNS], observed["units_sold"])
    prior_prices = observed["price"].astype(float).tolist()
    prior_units = observed["units_sold"].astype(float).tolist()
    recommendations: list[dict[str, object]] = []
    first_curve: pd.DataFrame | None = None
    reference_price = prior_prices[-1]

    for future_row in future.itertuples(index=False):
        date = pd.Timestamp(future_row.date)
        cost = float(future_row.unit_cost)
        lower = max(
            requested_min,
            cost / (1 - min_margin_pct),
            reference_price * (1 - max_change_pct),
        )
        upper = min(
            requested_max,
            reference_price * (1 + max_change_pct),
        )
        if lower > upper or lower > historical_max or upper < historical_min:
            raise ValueError(
                f"Price and margin constraints do not overlap for {date.date()}; adjust the bounds or margin."
            )
        candidates = np.linspace(lower, upper, 31)
        candidate_features = pd.DataFrame(
            [
                _feature_row(date, float(candidate), cost, prior_prices, prior_units)
                for candidate in candidates
            ],
            columns=FEATURE_COLUMNS,
        )
        expected_units = np.maximum(final_model.predict(candidate_features), 0)
        profits = (candidates - cost) * expected_units
        best_index = int(np.argmax(profits))
        selected_price = float(candidates[best_index])
        selected_units = float(expected_units[best_index])
        selected_profit = float(profits[best_index])
        recommendations.append(
            {
                "date": date,
                "unit_cost": cost,
                "reference_price": reference_price,
                "price_floor": lower,
                "price_ceiling": upper,
                "recommended_price": selected_price,
                "expected_units_sold": selected_units,
                "estimated_revenue": selected_price * selected_units,
                "estimated_profit": selected_profit,
            }
        )
        if first_curve is None:
            first_curve = pd.DataFrame(
                {
                    "candidate_price": candidates,
                    "estimated_units_sold": expected_units,
                    "estimated_profit": profits,
                }
            )
        reference_price = selected_price
        prior_prices.append(selected_price)
        prior_units.append(selected_units)

    result = pd.DataFrame.from_records(recommendations)
    curve = first_curve if first_curve is not None else pd.DataFrame()
    metrics: dict[str, object] = {
        "target": "Daily units sold at the observed historical price and calendar context.",
        "historical_days": int(len(observed)),
        "training_days": int(split),
        "holdout_days": int(holdout_count),
        "training_end": observed["date"].iloc[split - 1].date().isoformat(),
        "holdout_start": observed["date"].iloc[split].date().isoformat(),
        "holdout_end": observed["date"].iloc[-1].date().isoformat(),
        "model": model_metrics,
        "seasonal_naive_baseline": baseline_metrics,
        "future_days": int(len(future)),
        "price_constraints": {
            "min_price": requested_min,
            "max_price": requested_max,
            "min_margin_pct": float(min_margin_pct),
            "max_change_pct": float(max_change_pct),
            "candidate_count_per_day": 31,
        },
        "limitation": "Historical price/sales relationships are observational, not causal; review recommendations before use.",
    }
    return result, metrics, curve


def write_pricing_sample_csv(
    path: Path,
    historical_days: int = 240,
    future_days: int = 14,
) -> Path:
    """Write deterministic synthetic single-product sales and a future cost schedule."""
    if isinstance(historical_days, bool) or not isinstance(historical_days, int) or historical_days < MIN_HISTORICAL_DAYS:
        raise ValueError(f"historical_days must be an integer of at least {MIN_HISTORICAL_DAYS}.")
    if isinstance(future_days, bool) or not isinstance(future_days, int) or future_days <= 0:
        raise ValueError("future_days must be a positive integer.")
    rng = np.random.default_rng(42)
    dates = pd.date_range("2025-01-01", periods=historical_days + future_days, freq="D")
    records: list[dict[str, object]] = []
    for index, date in enumerate(dates):
        cost = 5.2 + 0.18 * np.sin(2 * np.pi * index / 45)
        if index < historical_days:
            price = float(rng.choice([8.0, 9.0, 10.0, 11.0]))
            weekly = 1.18 if date.day_of_week < 5 else 0.78
            seasonal = 1 + 0.18 * np.sin(2 * np.pi * index / 30)
            base_units = 72 * weekly * seasonal
            units = max(0, round(base_units * (price / 9.0) ** -1.25 + rng.normal(0, 4)))
            records.append(
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "price": price,
                    "units_sold": int(units),
                    "unit_cost": round(float(cost), 2),
                }
            )
        else:
            records.append(
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "price": "",
                    "units_sold": "",
                    "unit_cost": round(float(cost), 2),
                }
            )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame.from_records(records).to_csv(path, index=False)
    return path
