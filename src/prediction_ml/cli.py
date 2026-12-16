"""Command-line entry point for daily demand forecasting."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from prediction_ml.anomalies import detect_anomalies, evaluate_anomalies, load_binary_labels
from prediction_ml.behavior import load_event_log, run_behavior_prediction
from prediction_ml.data import load_daily_data, load_daily_series, load_future_features
from prediction_ml.evaluation import evaluate_forecast
from prediction_ml.features import make_supervised_frame
from prediction_ml.model import (
    MODEL_NAME,
    fit_model,
    forecast_demand,
    load_model_artifact,
    save_model_artifact,
)
from prediction_ml.pricing import load_pricing_data, run_pricing_scenarios
from prediction_ml.queue import load_queue_data, run_queue_estimation
from prediction_ml.plotting import (
    plot_anomalies,
    plot_behavior_probabilities,
    plot_forecast,
    plot_pricing_curve,
    plot_queue_estimates,
)
from prediction_ml.prediction_log import record_forecast, reconcile_predictions


def _evaluation_metrics(result, horizon: int) -> dict[str, object]:
    return {
        "model_mae": result.model_mae,
        "baseline_mae": result.seasonal_naive_mae,
        "model_wape_percent": result.model_wape_percent,
        "seasonal_naive_mae": result.seasonal_naive_mae,
        "seasonal_naive_wape_percent": result.seasonal_naive_wape_percent,
        "last_value_mae": result.last_value_mae,
        "last_value_wape_percent": result.last_value_wape_percent,
        "best_baseline": result.best_baseline_name,
        "model_beats_baselines": result.model_beats_baselines,
        "forecast_eligibility": (
            "layak_jadi_patokan_awal"
            if result.model_beats_baselines and result.split_count >= 5
            else "jangan_diandalkan"
        ),
        "evaluation_folds": result.split_count,
        "evaluation_end": str(pd.Timestamp(result.fold_predictions["date"].max()).date()),
        "evaluation_horizon": horizon,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="prediction-ml")
    commands = parser.add_subparsers(dest="command", required=True)
    forecast = commands.add_parser("forecast", help="forecast a daily numeric target")
    forecast.add_argument("--input", required=True, type=Path, help="daily history file")
    forecast.add_argument("--date-column", default="date")
    forecast.add_argument("--target-column", default="demand")
    forecast.add_argument("--horizon", type=int, default=7)
    forecast.add_argument(
        "--feature-columns",
        help="comma-separated numeric features known historically and at forecast time",
    )
    forecast.add_argument(
        "--future-features",
        type=Path,
        help="file with one date and all known feature values per forecast date",
    )
    forecast.add_argument(
        "--allow-negative",
        action="store_true",
        help="allow targets and forecasts below zero (for example, temperature changes)",
    )
    forecast.add_argument("--save-model", type=Path, help="save fitted Ridge model artifact")
    forecast.add_argument("--load-model", type=Path, help="reuse a trusted saved model")
    forecast.add_argument(
        "--prediction-log",
        type=Path,
        help="CSV audit log path (defaults to <output-dir>/prediction_log.csv)",
    )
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
    behavior.add_argument(
        "--threshold",
        type=float,
        default=0.25,
        help="probability cutoff for classifying a likely return (default: 0.25)",
    )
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
            predictions, metrics = run_behavior_prediction(
                events,
                threshold=args.threshold,
            )
            args.output_dir.mkdir(parents=True, exist_ok=True)
            predictions.to_csv(args.output_dir / "behavior_predictions.csv", index=False)
            with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as file:
                json.dump(metrics, file, indent=2)
                file.write("\n")
            plot_behavior_probabilities(
                predictions,
                args.output_dir / "behavior.png",
                threshold=args.threshold,
            )
            print(
                "Seven-day return scores created for "
                f"{metrics['latest_snapshot_users']} users "
                f"at {metrics['latest_snapshot_date']}."
            )
            print(
                f"Holdout at threshold {args.threshold:.2f}: "
                f"precision={metrics['model']['precision']:.3f}, "
                f"recall={metrics['model']['recall']:.3f}, "
                f"F1={metrics['model']['f1']:.3f}; "
                f"baseline F1={metrics['baseline']['f1']:.3f}"
            )
            print(
                "Latest snapshot predictions above threshold: "
                f"{metrics['latest_snapshot_predicted_returns']} of "
                f"{metrics['latest_snapshot_users']} users"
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

        if args.command == "anomalies":
            series = load_daily_series(
                args.input,
                date_column=args.date_column,
                target_column=args.target_column,
            )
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

        feature_columns = [
            column.strip()
            for column in (args.feature_columns or "").split(",")
            if column.strip()
        ]
        if args.future_features and not feature_columns:
            raise ValueError("--future-features requires --feature-columns.")
        if feature_columns and not args.future_features:
            raise ValueError(
                "--feature-columns requires --future-features so future values are known."
            )
        enforce_non_negative = not args.allow_negative
        series, historical_features = load_daily_data(
            args.input,
            args.date_column,
            args.target_column,
            feature_columns,
            enforce_non_negative=enforce_non_negative,
        )
        expected_dates = pd.date_range(
            series.index[-1] + pd.Timedelta(days=1),
            periods=args.horizon,
            freq="D",
        )
        future_features = (
            load_future_features(
                args.future_features,
                args.date_column,
                feature_columns,
                expected_dates,
            )
            if args.future_features
            else None
        )
        if args.load_model:
            artifact = load_model_artifact(args.load_model)
            if artifact.get("target_column") != args.target_column:
                raise ValueError("Saved model target column does not match --target-column.")
            if artifact.get("feature_columns") != feature_columns:
                raise ValueError("Saved model feature columns do not match --feature-columns.")
            if artifact.get("enforce_non_negative") != enforce_non_negative:
                raise ValueError(
                    "Saved model non-negative constraint does not match this run."
                )
            evaluation_metrics = artifact.get("evaluation_metrics")
            if not isinstance(evaluation_metrics, dict):
                raise ValueError(
                    "Saved model has no validation metrics; train and save a new artifact first."
                )
            fitted_model = artifact["model"]
            model_source = "saved"
            evaluation_source = "saved-artifact"
        else:
            evaluation = evaluate_forecast(
                series,
                horizon=args.horizon,
                exogenous=historical_features,
                enforce_non_negative=enforce_non_negative,
            )
            evaluation_metrics = _evaluation_metrics(evaluation, args.horizon)
            evaluation_source = "current-input"
            training_features, target_change = make_supervised_frame(
                series, historical_features
            )
            fitted_model = fit_model(training_features, target_change)
            model_source = "trained"
        forecast = forecast_demand(
            series,
            horizon=args.horizon,
            exogenous=historical_features,
            future_exogenous=future_features,
            enforce_non_negative=enforce_non_negative,
            model=fitted_model,
        )

        args.output_dir.mkdir(parents=True, exist_ok=True)
        forecast.index.name = "date"
        forecast.to_frame(name="forecast").to_csv(args.output_dir / "forecast.csv")
        metrics = {
            **evaluation_metrics,
            "horizon": args.horizon,
            "model": MODEL_NAME,
            "model_source": model_source,
            "evaluation_source": evaluation_source,
            "negative_values_allowed": args.allow_negative,
        }
        with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as file:
            json.dump(metrics, file, indent=2)
            file.write("\n")
        if not args.load_model:
            evaluation.fold_predictions.to_csv(
                args.output_dir / "backtest_predictions.csv", index=False
            )
        plot_forecast(series, forecast, args.output_dir / "forecast.png")
        if args.save_model:
            save_model_artifact(
                args.save_model,
                fitted_model,
                target_column=args.target_column,
                feature_columns=feature_columns,
                enforce_non_negative=enforce_non_negative,
                evaluation_metrics=evaluation_metrics,
            )
        log_path = args.prediction_log or args.output_dir / "prediction_log.csv"
        reconciled = reconcile_predictions(
            log_path,
            series,
            target_column=args.target_column,
        )
        record_forecast(
            log_path,
            forecast,
            target_column=args.target_column,
            source_file=args.input,
            training_end=series.index[-1],
            model_name=MODEL_NAME,
        )
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    print(
        f"Rolling holdout MAE: model={metrics['model_mae']:.2f}, "
        f"seasonal={metrics['seasonal_naive_mae']:.2f}, "
        f"last-value={metrics['last_value_mae']:.2f}"
    )
    print(
        f"Rolling holdout WAPE: model={metrics['model_wape_percent']:.2f}%, "
        f"seasonal={metrics['seasonal_naive_wape_percent']:.2f}%, "
        f"last-value={metrics['last_value_wape_percent']:.2f}% "
        f"({metrics['evaluation_folds']} folds; through {metrics['evaluation_end']})"
    )
    if not metrics["model_beats_baselines"]:
        print(
            "Warning: Ridge did not beat the best simple baseline "
            f"({metrics['best_baseline']}); review the metrics before relying on it."
        )
    if reconciled:
        print(f"Actual values reconciled for {reconciled} previous predictions.")
    if args.save_model:
        print(f"Model saved to: {args.save_model.resolve()}")
    if args.load_model:
        print(f"Loaded saved model from: {args.load_model.resolve()}")
        print("Validation metrics are from the saved model artifact; no model was refit.")
    print(f"Prediction audit log: {log_path.resolve()}")
    print(f"Forecast saved to: {args.output_dir.resolve()}")
    return 0
