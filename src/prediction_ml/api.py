"""Optional local FastAPI wrapper around the forecast CLI workflow."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from prediction_ml.cli import main as run_cli


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    history: list[dict[str, Any]] = Field(min_length=59, max_length=100_000)
    date_column: str = "date"
    target_column: str = "demand"
    horizon: int = Field(default=7, ge=1, le=90)
    feature_columns: list[str] = Field(default_factory=list)
    future_features: list[dict[str, Any]] | None = None
    allow_negative: bool = False


def create_app(
    *,
    output_dir: Path | None = None,
    prediction_log: Path | None = None,
) -> FastAPI:
    """Create an API app; by default, store results locally under outputs/api."""
    app = FastAPI(
        title="Prediction ML API",
        version="0.2.0",
        description="Local, experimental daily forecasting API.",
    )
    result_dir = Path(output_dir or os.environ.get("PREDICTION_ML_API_OUTPUT", "outputs/api"))
    log_path = Path(prediction_log or result_dir / "prediction_log.csv")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/forecast")
    def forecast(request: ForecastRequest) -> dict[str, Any]:
        history_frame = pd.DataFrame(request.history)
        if request.feature_columns:
            if request.future_features is None:
                raise HTTPException(
                    status_code=422,
                    detail="future_features is required when feature_columns are used.",
                )
        elif request.future_features is not None:
            raise HTTPException(
                status_code=422,
                detail="feature_columns must be provided with future_features.",
            )

        try:
            with tempfile.TemporaryDirectory(prefix="prediction-ml-api-") as directory:
                input_path = Path(directory) / "history.csv"
                history_frame.to_csv(input_path, index=False)
                arguments = [
                    "forecast",
                    "--input", str(input_path),
                    "--date-column", request.date_column,
                    "--target-column", request.target_column,
                    "--horizon", str(request.horizon),
                    "--output-dir", str(result_dir),
                    "--prediction-log", str(log_path),
                ]
                if request.feature_columns:
                    arguments.extend(
                        ["--feature-columns", ",".join(request.feature_columns)]
                    )
                    future_path = Path(directory) / "future_features.csv"
                    pd.DataFrame(request.future_features).to_csv(future_path, index=False)
                    arguments.extend(["--future-features", str(future_path)])
                if request.allow_negative:
                    arguments.append("--allow-negative")
                stdout = io.StringIO()
                stderr = io.StringIO()
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    exit_code = run_cli(arguments)
                if exit_code:
                    message = stderr.getvalue().strip() or stdout.getvalue().strip()
                    raise ValueError(message or "Forecast validation failed.")

            forecast_frame = pd.read_csv(result_dir / "forecast.csv")
            metrics = json.loads((result_dir / "metrics.json").read_text(encoding="utf-8"))
            return {
                "forecast": forecast_frame.to_dict(orient="records"),
                "metrics": metrics,
                "warning": (
                    None
                    if metrics["model_beats_baselines"]
                    else f"Ridge did not beat the {metrics['best_baseline']} baseline."
                ),
            }
        except (OSError, ValueError, pd.errors.ParserError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    return app


app = create_app()
