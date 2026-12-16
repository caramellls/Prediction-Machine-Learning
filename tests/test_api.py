from __future__ import annotations

import pandas as pd
from fastapi.testclient import TestClient

from prediction_ml.api import create_app


def history_rows(days: int = 80) -> list[dict[str, object]]:
    dates = pd.date_range("2025-01-01", periods=days, freq="D")
    return [
        {"date": date.strftime("%Y-%m-%d"), "demand": 100 + step % 7}
        for step, date in enumerate(dates)
    ]


def test_api_returns_forecast_metrics_and_persists_audit(tmp_path):
    output = tmp_path / "api_output"
    log = tmp_path / "prediction_log.csv"
    client = TestClient(create_app(output_dir=output, prediction_log=log))

    response = client.post(
        "/forecast",
        json={"history": history_rows(), "horizon": 3},
    )

    assert response.status_code == 200
    result = response.json()
    assert len(result["forecast"]) == 3
    assert "model_wape_percent" in result["metrics"]
    assert log.is_file()


def test_api_rejects_duplicate_dates_with_clear_validation_error(tmp_path):
    rows = history_rows()
    rows[1]["date"] = rows[0]["date"]
    client = TestClient(create_app(output_dir=tmp_path / "output"))

    response = client.post("/forecast", json={"history": rows, "horizon": 2})

    assert response.status_code == 422
    assert "duplicate dates" in response.json()["detail"].lower()
