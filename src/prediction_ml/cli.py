"""Command-line entry point for daily demand forecasting."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from prediction_ml.anomalies import detect_anomalies, evaluate_anomalies, load_binary_labels
from prediction_ml.behavior import load_event_log, run_behavior_prediction
from prediction_ml.data import load_daily_series
from prediction_ml.evaluation import evaluate_forecast
from prediction_ml.model import forecast_demand
from prediction_ml.pricing import load_pricing_data, run_pricing_scenarios
from prediction_ml.queue import load_queue_data, run_queue_estimation
from prediction_ml.plotting import (
    plot_anomalies,
    plot_behavior_probabilities,
    plot_forecast,
    plot_pricing_curve,
    plot_queue_estimates,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="prediction-ml")
    commands = parser.add_subparsers(dest="command", required=True)
    forecast = commands.add_parser("forecast", help="forecast daily demand from a CSV")
    forecast.add_argument("--input", required=True, type=Path, help="daily demand CSV")
    forecast.add_argument("--date-column", default="date")
    forecast.add_argument("--target-column", default="demand")
    forecast.add_argument("--horizon", type=int, default=7)
    forecast.add_argument("--output-dir", type=Path, default=Path("outputs/forecast"))
    anomalies = commands.add_parser(
        "anomalies", help="detect unusual historical daily demand"
    )
    anomalies.add_argument("--input", required=True, type=Path, help="daily demand CSV")
    anomalies.add_argument("--date-column", default="date")
    anomalies.add_argument("--target-column", default="demand")
    anomalies.add_argument(
        "--label-column",
        help="optional 0/1 ground-truth column used only to report evaluation metrics",
    )
    anomalies.add_argument("--contamination", type=float, default=0.03)
    anomalies.add_argument("--output-dir", type=Path, default=Path("outputs/anomalies"))
    behavior = commands.add_parser(
        "behavior", help="estimate seven-day user return from activity events"
    )
    behavior.add_argument("--input", required=True, type=Path, help="user event CSV")
    behavior.add_argument("--output-dir", type=Path, default=Path("outputs/behavior"))
    queue = commands.add_parser(
        "queue", help="estimate queue wait from hourly arrivals and capacity"
    )
    queue.add_argument("--input", required=True, type=Path, help="hourly queue CSV")
    queue.add_argument("--target-wait-minutes", type=float, default=10.0)
    queue.add_argument("--output-dir", type=Path, default=Path("outputs/queue"))
    pricing = commands.add_parser(
        "pricing", help="simulate a constrained daily price scenario"
    )
    pricing.add_argument("--input", required=True, type=Path, help="single-product daily CSV")
    pricing.add_argument("--min-price", type=float)
    pricing.add_argument("--max-price", type=float)
    pricing.add_argument("--min-margin-pct", type=float, default=0.0)
    pricing.add_argument("--max-change-pct", type=float, default=0.1)
    pricing.add_argument("--output-dir", type=Path, default=Path("outputs/pricing"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "behavior":
            events = load_event_log(args.input)
            predictions, metrics = run_behavior_prediction(events)
            args.output_dir.mkdir(parents=True, exist_ok=True)
            predictions.to_csv(args.output_dir / "behavior_predictions.csv", index=False)
            with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as file:
                json.dump(metrics, file, indent=2)
                file.write("\n")
            plot_behavior_probabilities(predictions, args.output_dir / "behavior.png")
            print(
                "Seven-day return scores created for "
                f"{metrics['latest_snapshot_users']} users "
                f"at {metrics['latest_snapshot_date']}."
            )
            print(
                "Holdout F1: "
                f"model={metrics['model']['f1']:.3f}, "
                f"baseline={metrics['baseline']['f1']:.3f}"
            )
            print(f"Behavior results saved to: {args.output_dir.resolve()}")
            return 0

        if args.command == "queue":
            queue_data = load_queue_data(args.input)
            predictions, metrics = run_queue_estimation(
                queue_data,
                target_wait_minutes=args.target_wait_minutes,
            )
            args.output_dir.mkdir(parents=True, exist_ok=True)
            predictions.to_csv(args.output_dir / "queue_predictions.csv", index=False)
            with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as file:
                json.dump(metrics, file, indent=2)
                file.write("\n")
            plot_queue_estimates(
                queue_data,
                predictions,
                args.output_dir / "queue.png",
            )
            print(
                "Queue estimates created for "
                f"{metrics['future_intervals']} future hourly intervals."
            )
            print(
                "Holdout MAE: "
                f"model={metrics['model']['mae']:.2f} min, "
                f"median baseline={metrics['baseline']['mae']:.2f} min"
            )
            print(
                "Intervals needing more capacity: "
                f"{int((predictions['additional_capacity_required'] > 0).sum())}"
            )
            print(f"Queue results saved to: {args.output_dir.resolve()}")
            return 0

        if args.command == "pricing":
            pricing_data = load_pricing_data(args.input)
            recommendations, metrics, curve = run_pricing_scenarios(
                pricing_data,
                min_price=args.min_price,
                max_price=args.max_price,
                min_margin_pct=args.min_margin_pct,
                max_change_pct=args.max_change_pct,
            )
            args.output_dir.mkdir(parents=True, exist_ok=True)
            recommendations.to_csv(args.output_dir / "pricing_recommendations.csv", index=False)
            with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as file:
                json.dump(metrics, file, indent=2)
                file.write("\n")
            plot_pricing_curve(curve, recommendations, args.output_dir / "pricing.png")
            first = recommendations.iloc[0]
            print(
                f"First scenario price: {first['recommended_price']:.2f}; "
                f"estimated units={first['expected_units_sold']:.1f}, "
                f"gross profit={first['estimated_profit']:.2f}"
            )
            print(
                "Holdout sales MAE: "
                f"model={metrics['model']['mae']:.2f}, "
                f"seasonal baseline={metrics['seasonal_naive_baseline']['mae']:.2f}"
            )
            print(f"Pricing scenarios saved to: {args.output_dir.resolve()}")
            return 0

        series = load_daily_series(
            args.input,
            date_column=args.date_column,
            target_column=args.target_column,
        )
        if args.command == "anomalies":
            results = detect_anomalies(series, contamination=args.contamination)
            metrics: dict[str, object] = {
                "input_rows": int(len(series)),
                "contamination": args.contamination,
                "flag_counts": {
                    "seasonal": int(results["seasonal_flag"].fillna(False).sum()),
                    "isolation_forest": int(results["isolation_flag"].fillna(False).sum()),
                },
                "evaluation_note": (
                    "Metrics, when present, apply only to explicitly labelled input; "
                    "synthetic example metrics do not establish real-world accuracy."
                ),
            }
            if args.label_column:
                labels = load_binary_labels(
                    args.input,
                    series,
                    label_column=args.label_column,
                    date_column=args.date_column,
                )
                metrics["evaluation"] = evaluate_anomalies(results, labels)

            args.output_dir.mkdir(parents=True, exist_ok=True)
            results.to_csv(args.output_dir / "anomalies.csv")
            with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as file:
                json.dump(metrics, file, indent=2)
                file.write("\n")
            plot_anomalies(results, args.output_dir / "anomalies.png")
            print(
                "Anomalies flagged: "
                f"seasonal={metrics['flag_counts']['seasonal']}, "
                f"Isolation Forest={metrics['flag_counts']['isolation_forest']}"
            )
            if "evaluation" in metrics:
                evaluation = metrics["evaluation"]
                print(
                    "Labelled F1: "
                    f"seasonal={evaluation['seasonal']['f1']:.3f}, "
                    f"Isolation Forest={evaluation['isolation_forest']['f1']:.3f}"
                )
            print(f"Anomaly results saved to: {args.output_dir.resolve()}")
            return 0

        evaluation = evaluate_forecast(series, horizon=args.horizon)
        forecast = forecast_demand(series, horizon=args.horizon)

        args.output_dir.mkdir(parents=True, exist_ok=True)
        forecast.index.name = "date"
        forecast.to_frame(name="forecast").to_csv(args.output_dir / "forecast.csv")
        metrics = {
            "model_mae": evaluation.model_mae,
            "baseline_mae": evaluation.baseline_mae,
            "horizon": args.horizon,
        }
        with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as file:
            json.dump(metrics, file, indent=2)
            file.write("\n")
        plot_forecast(series, forecast, args.output_dir / "forecast.png")
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    print(f"Model MAE: {evaluation.model_mae:.2f}")
    print(f"Seasonal-naive MAE: {evaluation.baseline_mae:.2f}")
    print(f"Forecast saved to: {args.output_dir.resolve()}")
    return 0
