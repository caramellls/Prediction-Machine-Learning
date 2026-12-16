import json

import pandas as pd
import pytest

from prediction_ml.anomalies import load_binary_labels
from prediction_ml.data import load_daily_series, read_tabular_file
from prediction_ml.behavior import load_event_log
from prediction_ml.cli import main


def write_table(path, frame, suffix):
    if suffix == ".csv":
        frame.to_csv(path, index=False)
    elif suffix in {".tsv", ".tab"}:
        frame.to_csv(path, index=False, sep="\t")
    elif suffix == ".json":
        path.write_text(frame.to_json(orient="records", date_format="iso"), encoding="utf-8")
    elif suffix in {".jsonl", ".ndjson"}:
        path.write_text(
            frame.to_json(orient="records", lines=True, date_format="iso"),
            encoding="utf-8",
        )
    elif suffix == ".xlsx":
        frame.to_excel(path, index=False, engine="openpyxl")
    return path


@pytest.mark.parametrize("suffix", [".csv", ".tsv", ".json", ".jsonl", ".xlsx"])
def test_read_tabular_file_formats_and_daily_loader(tmp_path, suffix):
    frame = pd.DataFrame(
        {
            "date": ["2025-01-01", "2025-01-02"],
            "demand": [10, 12],
        }
    )
    path = write_table(tmp_path / f"demand{suffix}", frame, suffix)

    loaded = read_tabular_file(path)
    series = load_daily_series(path)

    assert list(loaded.columns) == ["date", "demand"]
    assert series.tolist() == [10, 12]


def test_shared_reader_supports_excel_for_behavior_and_labels(tmp_path):
    event_path = tmp_path / "events.xlsx"
    pd.DataFrame(
        {
            "user_id": ["u-1", "u-1"],
            "event_time": ["2025-01-01T09:00:00Z", "2025-01-02T09:00:00Z"],
        }
    ).to_excel(event_path, index=False, engine="openpyxl")
    events = load_event_log(event_path)
    series = pd.Series(
        [10.0, 11.0],
        index=pd.to_datetime(["2025-01-01", "2025-01-02"]),
        name="demand",
    )
    label_path = tmp_path / "labels.json"
    label_path.write_text(
        json.dumps(
            [
                {"date": "2025-01-01", "known_anomaly": 0},
                {"date": "2025-01-02", "known_anomaly": 1},
            ]
        ),
        encoding="utf-8",
    )
    labels = load_binary_labels(label_path, series, "known_anomaly")

    assert len(events) == 2
    assert labels.tolist() == [False, True]


def test_shared_reader_rejects_unknown_extensions(tmp_path):
    path = tmp_path / "demand.parquet"
    path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported input format"):
        read_tabular_file(path)


@pytest.mark.parametrize("suffix", [".json", ".xlsx"])
def test_forecast_cli_accepts_non_csv_input(tmp_path, suffix):
    dates = pd.date_range("2025-01-01", periods=60, freq="D")
    frame = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "demand": range(60)})
    input_path = write_table(tmp_path / f"demand{suffix}", frame, suffix)
    output = tmp_path / "outputs"

    assert main(
        [
            "forecast",
            "--input",
            str(input_path),
            "--horizon",
            "1",
            "--output-dir",
            str(output),
        ]
    ) == 0
    assert len(pd.read_csv(output / "forecast.csv")) == 1
