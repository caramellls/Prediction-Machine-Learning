from __future__ import annotations

from pathlib import Path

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
    assert app.title[0].value == "Prediction ML"
    assert any("Historical data file" in item.label for item in app.file_uploader)
