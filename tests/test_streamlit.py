from __future__ import annotations

from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest


def test_streamlit_upload_app_renders_without_user_file():
    app_path = (
        Path(__file__).parents[1]
        / "src"
        / "prediction_ml"
        / "streamlit_app.py"
    )

    app = AppTest.from_file(str(app_path)).run(timeout=30)

    assert not app.exception
    assert app.title[0].value == "Prediksi harian"
    assert any("File data historis" in item.label for item in app.file_uploader)
    assert any("Privasi dan batas penggunaan" in item.label for item in app.expander)


def test_new_short_upload_clears_previous_results_and_shows_plain_error():
    app_path = (
        Path(__file__).parents[1]
        / "src"
        / "prediction_ml"
        / "streamlit_app.py"
    )
    app = AppTest.from_file(str(app_path)).run(timeout=30)
    app.session_state["forecast_frame"] = pd.DataFrame(
        {"date": ["2026-01-01"], "forecast": [28.2]}
    )
    app.session_state["forecast_history"] = pd.Series(
        [28.0], index=pd.to_datetime(["2025-12-31"]), name="temperature"
    )
    app.session_state["forecast_metrics"] = {"model_beats_baselines": True}
    app.session_state["forecast_result_signature"] = "previous-run"
    app.session_state["history_upload_signature"] = "previous-file"

    app.file_uploader[0].upload(
        "short.csv",
        b"date,demand\n2026-01-01,20\n2026-01-02,22\n",
        "text/csv",
    )
    app.run(timeout=30)

    assert "forecast_frame" not in app.session_state
    assert not any(item.value == "Hasil prediksi" for item in app.subheader)

    app.button[0].click().run(timeout=30)
    assert any("minimal 59 hari" in item.value for item in app.error)
    assert "forecast_frame" not in app.session_state


def test_successful_forecast_shows_ranges_and_can_validate_actuals(tmp_path, monkeypatch):
    app_path = (
        Path(__file__).parents[1]
        / "src"
        / "prediction_ml"
        / "streamlit_app.py"
    )
    dates = pd.date_range("2025-01-01", periods=65, freq="D")
    values = [100 + index + (index % 7) * 3 for index in range(len(dates))]
    history = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "demand": values})
    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(str(app_path)).run(timeout=30)
    app.file_uploader[0].upload(
        "history.csv",
        history.to_csv(index=False).encode("utf-8"),
        "text/csv",
    )
    app.run(timeout=30)
    app.button[0].click().run(timeout=60)

    assert not app.exception
    assert app.echarts_chart
    assert app.session_state["forecast_history"].size == len(history)
    assert app.session_state["forecast_frame"].shape[0] == 7
    assert {"lower_80", "upper_80", "backtest_error_samples"}.issubset(
        app.session_state["forecast_frame"].columns
    )
    assert any(item.label == "Rata-rata meleset model" for item in app.metric)
    assert any(item.label == "Meleset relatif" for item in app.metric)
    assert any(item.label == "Kelayakan pada uji historis" for item in app.metric)
    model_error = next(item.value for item in app.metric if item.label == "Rata-rata meleset model")
    relative_error = next(item.value for item in app.metric if item.label == "Meleset relatif")
    assert "," in model_error and "." not in model_error
    assert "," in relative_error and "." not in relative_error
    assert "Tanggal" in app.dataframe[0].value.columns
    assert "Permintaan" in app.dataframe[0].value.columns
    assert "Rentang indikatif (80%)" in app.dataframe[-1].value.columns
    assert app.selectbox[-1].value == 60
    assert not app.multiselect
    assert any("Tidak ada kolom faktor tambahan" in item.value for item in app.caption)
    assert not any("No options to select" in item.value for item in app.caption)

    forecast = app.session_state["forecast_frame"]
    actuals = pd.DataFrame(
        {
            "date": pd.to_datetime(forecast["date"]).dt.strftime("%Y-%m-%d"),
            "demand": forecast["forecast"] + 5,
        }
    )
    app.file_uploader[1].upload(
        "actual.csv",
        actuals.to_csv(index=False).encode("utf-8"),
        "text/csv",
    )
    app.run(timeout=30)
    next(button for button in app.button if button.label == "Hitung error ramalan lama").click().run(timeout=30)
    assert any("nilai ramalan sudah dicocokkan" in item.value for item in app.success)
