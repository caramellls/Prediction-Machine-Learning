from __future__ import annotations

import json

import pandas as pd

from prediction_ml.cli import main
from prediction_ml.data import write_sample_csv


def test_cli_writes_forecast_metrics_chart_and_audit(tmp_path, capsys):
    input_path = write_sample_csv(tmp_path / "input.csv", days=120)
    output_dir = tmp_path / "results"

    exit_code = main(
        ["forecast", "--input", str(input_path), "--horizon", "5", "--output-dir", str(output_dir)]
    )

    assert exit_code == 0
    for filename in (
        "forecast.csv", "metrics.json", "forecast.png", "backtest_predictions.csv",
        "prediction_log.csv",
    ):
        assert (output_dir / filename).is_file()
    forecast = pd.read_csv(output_dir / "forecast.csv")
    assert forecast.columns.tolist() == ["date", "forecast"]
    assert len(forecast) == 5
    metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["model_mae"] >= 0
    assert metrics["baseline_mae"] >= 0
    assert metrics["last_value_mae"] >= 0
    assert metrics["model_wape_percent"] >= 0
    assert metrics["evaluation_folds"] == 8
    assert metrics["forecast_eligibility"] == (
        "layak_jadi_patokan_awal"
        if metrics["model_beats_baselines"] and metrics["evaluation_folds"] >= 5
        else "jangan_diandalkan"
    )
    assert "Rolling holdout MAE" in capsys.readouterr().out
    audit = pd.read_csv(output_dir / "prediction_log.csv")
    assert len(audit) == 5
    assert set(audit["status"]) == {"pending"}


def test_cli_uses_default_columns_horizon_and_output_directory(tmp_path, monkeypatch):
    input_path = write_sample_csv(tmp_path / "input.csv", days=100)
    monkeypatch.chdir(tmp_path)

    exit_code = main(["forecast", "--input", str(input_path)])

    output_dir = tmp_path / "outputs" / "forecast"
    assert exit_code == 0
    assert len(pd.read_csv(output_dir / "forecast.csv")) == 7


def test_cli_reports_invalid_input_and_returns_nonzero(tmp_path, capsys):
    input_path = tmp_path / "invalid.csv"
    input_path.write_text("demand\n10\n", encoding="utf-8")

    exit_code = main(
        ["forecast", "--input", str(input_path), "--output-dir", str(tmp_path / "out")]
    )

    captured = capsys.readouterr()
    assert exit_code != 0
    assert "error:" in captured.err
    assert "date" in captured.err
    assert not (tmp_path / "out").exists()


def test_cli_uses_known_future_features_saves_model_and_reconciles_log(tmp_path):
    dates = pd.date_range("2025-01-01", periods=80, freq="D")
    history = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "demand": [100 + day % 7 + (day % 3) * 4 for day in range(80)],
            "promotion": [day % 2 for day in range(80)],
        }
    )
    history_path = tmp_path / "history.csv"
    history.to_csv(history_path, index=False)
    future = pd.DataFrame(
        {
            "date": pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=2).strftime("%Y-%m-%d"),
            "promotion": [1, 0],
        }
    )
    future_path = tmp_path / "future.csv"
    future.to_csv(future_path, index=False)
    output = tmp_path / "outputs"
    log_path = tmp_path / "prediction_log.csv"
    model_path = tmp_path / "ridge.joblib"

    assert main(
        [
            "forecast", "--input", str(history_path), "--horizon", "2",
            "--feature-columns", "promotion", "--future-features", str(future_path),
            "--save-model", str(model_path), "--prediction-log", str(log_path),
            "--output-dir", str(output),
        ]
    ) == 0
    assert model_path.is_file()
    first_log = pd.read_csv(log_path)
    assert set(first_log["status"]) == {"pending"}
    assert set(first_log["source_sha256"].str.len()) == {64}

    actual_rows = future.assign(demand=[110, 112])
    updated_history = pd.concat([history, actual_rows], ignore_index=True)
    updated_path = tmp_path / "updated.csv"
    updated_history.to_csv(updated_path, index=False)
    next_future = pd.DataFrame(
        {
            "date": pd.date_range(updated_history["date"].iloc[-1], periods=3)[1:].strftime("%Y-%m-%d"),
            "promotion": [0, 1],
        }
    )
    next_future_path = tmp_path / "next_future.csv"
    next_future.to_csv(next_future_path, index=False)

    assert main(
        [
            "forecast", "--input", str(updated_path), "--horizon", "2",
            "--feature-columns", "promotion", "--future-features", str(next_future_path),
            "--load-model", str(model_path), "--prediction-log", str(log_path),
            "--output-dir", str(output),
        ]
    ) == 0
    final_log = pd.read_csv(log_path)
    old_predictions = final_log[final_log["forecast_date"].isin(future["date"])]
    assert set(old_predictions["status"]) == {"validated"}
    assert old_predictions["absolute_error"].notna().all()


def test_cli_requires_future_values_for_selected_features(tmp_path, capsys):
    dates = pd.date_range("2025-01-01", periods=80, freq="D")
    frame = pd.DataFrame(
        {"date": dates, "demand": range(80), "promotion": [0] * 80}
    )
    path = tmp_path / "history.csv"
    frame.to_csv(path, index=False)

    assert main(
        ["forecast", "--input", str(path), "--feature-columns", "promotion"]
    ) == 2
    assert "future-features" in capsys.readouterr().err
