from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import matplotlib
import pandas as pd

from prediction_ml.plotting import plot_forecast


def test_plot_forecast_writes_a_nonempty_png_with_expected_signature(tmp_path):
    history_index = pd.date_range("2025-01-01", periods=35, freq="D")
    forecast_index = pd.date_range("2025-02-05", periods=7, freq="D")
    history = pd.Series(range(35), index=history_index, name="demand")
    forecast = pd.Series(range(35, 42), index=forecast_index, name="forecast")
    output_path = tmp_path / "results" / "forecast.png"

    written_path = plot_forecast(history, forecast, output_path)

    assert written_path == output_path
    assert output_path.stat().st_size > 8
    assert output_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    config_dir = Path(matplotlib.get_configdir())
    assert config_dir.is_dir()
    assert os.access(config_dir, os.W_OK)


def test_plotting_import_uses_writable_cache_without_startup_warning():
    environment = os.environ.copy()
    environment.pop("MPLCONFIGDIR", None)

    result = subprocess.run(
        [sys.executable, "-c", "import prediction_ml.plotting"],
        capture_output=True,
        check=True,
        env=environment,
        text=True,
    )

    assert result.stderr == ""
