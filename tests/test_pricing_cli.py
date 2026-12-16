import json

import pandas as pd

from prediction_ml.cli import main
from prediction_ml.pricing import write_pricing_sample_csv


def test_pricing_cli_writes_recommendations_metrics_and_chart(tmp_path):
    input_path = write_pricing_sample_csv(tmp_path / "prices.csv", historical_days=180, future_days=5)
    output = tmp_path / "out"

    assert main(
        [
            "pricing",
            "--input",
            str(input_path),
            "--min-margin-pct",
            "0.15",
            "--max-change-pct",
            "0.1",
            "--output-dir",
            str(output),
        ]
    ) == 0

    recommendations = pd.read_csv(output / "pricing_recommendations.csv")
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert len(recommendations) == 5
    assert "estimated_profit" in recommendations
    assert metrics["price_constraints"]["max_change_pct"] == 0.1
    assert (output / "pricing.png").stat().st_size > 0
