"""Static chart output for observed demand and future predictions."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import gettempdir

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(gettempdir()) / "prediction-ml-matplotlib"),
)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


def plot_forecast(
    history: pd.Series,
    forecast: pd.Series,
    output_path: Path,
) -> Path:
    """Save a PNG chart with observed and forecast values clearly separated."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(history.index, history.values, label="Observed demand", color="#2563eb")
    axis.plot(
        forecast.index,
        forecast.values,
        label="Forecast",
        color="#f97316",
        marker="o",
    )
    axis.axvline(
        history.index[-1],
        color="#64748b",
        linestyle="--",
        label="Forecast boundary",
    )
    axis.set_title("Daily demand forecast")
    axis.set_xlabel("Date")
    axis.set_ylabel("Demand")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(output_path, format="png", dpi=160)
    plt.close(figure)
    return output_path


def plot_anomalies(results: pd.DataFrame, output_path: Path) -> Path:
    """Save demand history and highlight values flagged by either detector."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(results.index, results["demand"], color="#2563eb", label="Demand")
    seasonal = results["seasonal_flag"].fillna(False).astype(bool)
    isolation = results["isolation_flag"].fillna(False).astype(bool)
    if seasonal.any():
        axis.scatter(
            results.index[seasonal],
            results.loc[seasonal, "demand"],
            color="#9333ea",
            marker="x",
            s=75,
            label="Seasonal threshold",
            zorder=3,
        )
    if isolation.any():
        axis.scatter(
            results.index[isolation],
            results.loc[isolation, "demand"],
            facecolors="none",
            edgecolors="#f97316",
            marker="o",
            s=90,
            label="Isolation Forest",
            zorder=4,
        )
    axis.set_title("Daily demand anomaly detection")
    axis.set_xlabel("Date")
    axis.set_ylabel("Demand")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(output_path, format="png", dpi=160)
    plt.close(figure)
    return output_path


def plot_behavior_probabilities(
    predictions: pd.DataFrame,
    output_path: Path,
    threshold: float = 0.25,
) -> Path:
    """Save a histogram of latest-snapshot seven-day return estimates."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.hist(
        predictions["probability_return_7d"],
        bins=10,
        range=(0, 1),
        color="#2563eb",
        edgecolor="white",
    )
    axis.axvline(
        threshold,
        color="#f97316",
        linestyle="--",
        label=f"Decision threshold ({threshold:.2f})",
    )
    axis.set_title("Estimated seven-day user return probabilities")
    axis.set_xlabel("Estimated probability")
    axis.set_ylabel("Number of users")
    axis.set_xlim(0, 1)
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, format="png", dpi=160)
    plt.close(figure)
    return output_path


def plot_queue_estimates(
    history: pd.DataFrame,
    predictions: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Save recent observed queue waits and scheduled future estimates."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    observed = history.loc[history["avg_wait_minutes"].notna()].tail(72)

    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(
        observed["timestamp"],
        observed["avg_wait_minutes"],
        color="#2563eb",
        label="Observed average wait",
    )
    axis.plot(
        predictions["timestamp"],
        predictions["estimated_wait_minutes"],
        color="#f97316",
        marker="o",
        markersize=3,
        label="Estimated average wait",
    )
    axis.axvline(
        observed["timestamp"].iloc[-1],
        color="#64748b",
        linestyle="--",
        label="Schedule boundary",
    )
    axis.set_title("Hourly queue wait estimates")
    axis.set_xlabel("Time (UTC)")
    axis.set_ylabel("Average wait (minutes)")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(output_path, format="png", dpi=160)
    plt.close(figure)
    return output_path


def plot_pricing_curve(
    curve: pd.DataFrame,
    recommendations: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Show the first future date's estimated profit across allowed prices."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected = recommendations.iloc[0]

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.plot(
        curve["candidate_price"],
        curve["estimated_profit"],
        color="#2563eb",
        marker="o",
        markersize=4,
        label="Estimated gross profit",
    )
    axis.axvline(
        selected["recommended_price"],
        color="#f97316",
        linestyle="--",
        label=f"Selected price: {selected['recommended_price']:.2f}",
    )
    axis.set_title(f"Price scenario for {pd.Timestamp(selected['date']).date()}")
    axis.set_xlabel("Candidate price")
    axis.set_ylabel("Estimated gross profit")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, format="png", dpi=160)
    plt.close(figure)
    return output_path
