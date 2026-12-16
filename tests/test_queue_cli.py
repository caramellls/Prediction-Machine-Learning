import json

import pandas as pd

from prediction_ml.cli import main
from prediction_ml.queue import write_queue_sample_csv


def test_queue_cli_writes_predictions_metrics_and_chart(tmp_path):
    input_path = write_queue_sample_csv(tmp_path / "queue.csv", historical_hours=240)
    output = tmp_path / "out"

    assert main(
        [
            "queue",
            "--input",
            str(input_path),
            "--target-wait-minutes",
            "10",
            "--output-dir",
            str(output),
        ]
    ) == 0

    predictions = pd.read_csv(output / "queue_predictions.csv")
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert len(predictions) == 48
    assert {
        "timestamp",
        "arrivals",
        "capacity_per_hour",
        "estimated_wait_minutes",
        "capacity_for_target",
        "additional_capacity_required",
        "target_wait_met",
    } <= set(predictions)
    assert metrics["future_intervals"] == 48
    assert (output / "queue.png").stat().st_size > 0
