import json

import pandas as pd

from prediction_ml.behavior import write_behavior_sample_csv
from prediction_ml.cli import main


def test_behavior_cli_writes_prediction_metrics_and_chart(tmp_path):
    events = write_behavior_sample_csv(tmp_path / "events.csv")
    output = tmp_path / "out"

    assert main(["behavior", "--input", str(events), "--output-dir", str(output)]) == 0

    predictions = pd.read_csv(output / "behavior_predictions.csv")
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert len(predictions) > 0
    assert "probability_return_7d" in predictions
    assert "baseline" in metrics
    assert (output / "behavior.png").stat().st_size > 0
