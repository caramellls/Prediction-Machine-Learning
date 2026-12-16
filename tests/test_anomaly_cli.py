import json

import pandas as pd

from prediction_ml.cli import main
from prediction_ml.data import write_anomaly_sample_csv, write_sample_csv


def test_anomaly_cli_writes_labelled_outputs(tmp_path):
    input_path = write_anomaly_sample_csv(tmp_path / "sample.csv")
    output_dir = tmp_path / "outputs"

    assert main(
        [
            "anomalies",
            "--input",
            str(input_path),
            "--label-column",
            "known_anomaly",
            "--output-dir",
            str(output_dir),
        ]
    ) == 0

    results = pd.read_csv(output_dir / "anomalies.csv")
    metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert len(results) == 240
    assert {"seasonal_flag", "isolation_flag", "isolation_score"} <= set(results)
    assert "precision" in metrics["evaluation"]["seasonal"]
    assert (output_dir / "anomalies.png").stat().st_size > 0


def test_anomaly_cli_without_labels_does_not_claim_accuracy(tmp_path):
    input_path = write_sample_csv(tmp_path / "normal.csv", days=80)
    output_dir = tmp_path / "outputs"

    assert main(
        ["anomalies", "--input", str(input_path), "--output-dir", str(output_dir)]
    ) == 0

    metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert "evaluation" not in metrics
    assert "flag_counts" in metrics


def test_anomaly_cli_rejects_invalid_labels(tmp_path, capsys):
    path = write_anomaly_sample_csv(tmp_path / "sample.csv")
    frame = pd.read_csv(path)
    frame.loc[0, "known_anomaly"] = 3
    frame.to_csv(path, index=False)

    assert main(
        [
            "anomalies",
            "--input",
            str(path),
            "--label-column",
            "known_anomaly",
            "--output-dir",
            str(tmp_path / "outputs"),
        ]
    ) == 2
    assert "0 or 1" in capsys.readouterr().err
