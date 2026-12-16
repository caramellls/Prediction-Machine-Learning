"""Optional local Streamlit file-upload interface for daily forecasts."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
import tempfile

import pandas as pd
import streamlit as st

from prediction_ml.cli import main as run_cli


SUPPORTED_SUFFIXES = [".csv", ".tsv", ".tab", ".json", ".jsonl", ".ndjson", ".xlsx"]
OUTPUT_DIR = Path("outputs/streamlit")


def _read_upload(upload: object) -> pd.DataFrame:
    name = str(getattr(upload, "name", "upload.csv"))
    suffix = Path(name).suffix.lower()
    payload = getattr(upload, "getvalue")()
    if suffix == ".csv":
        return pd.read_csv(BytesIO(payload))
    if suffix in {".tsv", ".tab"}:
        return pd.read_csv(BytesIO(payload), sep="\t")
    if suffix == ".json":
        return pd.read_json(BytesIO(payload), orient="records")
    if suffix in {".jsonl", ".ndjson"}:
        return pd.read_json(BytesIO(payload), orient="records", lines=True)
    if suffix == ".xlsx":
        return pd.read_excel(BytesIO(payload), sheet_name=0, engine="openpyxl")
    raise ValueError(f"Unsupported input format: {suffix}")


st.set_page_config(page_title="Prediction ML", page_icon="📈", layout="wide")
st.title("Prediction ML")
st.caption("Upload daily history, review holdout accuracy, and inspect a forecast.")
st.info(
    "Use data you have permission to process. Forecasts are estimates; check the "
    "baseline comparison before using them."
)

history_upload = st.file_uploader(
    "Historical data file",
    type=[suffix.removeprefix(".") for suffix in SUPPORTED_SUFFIXES],
)
if history_upload is None:
    st.code(
        "date,demand\n2026-01-01,120\n2026-01-02,135\n...",
        language="csv",
    )
    st.stop()

try:
    history_frame = _read_upload(history_upload)
except (ValueError, OSError, pd.errors.ParserError) as error:
    st.error(str(error))
    st.stop()

if history_frame.empty:
    st.error("The uploaded history file is empty.")
    st.stop()

columns = list(history_frame.columns)
date_column = st.selectbox("Date column", columns, index=0)
numeric_columns = [
    name for name in columns if name != date_column and pd.api.types.is_numeric_dtype(history_frame[name])
]
if not numeric_columns:
    st.error("The file needs a numeric target column.")
    st.stop()
target_column = st.selectbox("Target to forecast", numeric_columns)
feature_candidates = [
    name for name in numeric_columns if name != target_column
]
feature_columns = st.multiselect(
    "Optional known features (promo, holiday flag, stock, etc.)",
    feature_candidates,
    help="When selected, upload a second file containing their known values for every forecast date.",
)
future_upload = None
if feature_columns:
    future_upload = st.file_uploader(
        "Future-known feature values",
        type=[suffix.removeprefix(".") for suffix in SUPPORTED_SUFFIXES],
        key="future_features",
    )
    if future_upload is None:
        st.warning("Upload future feature values for the complete forecast horizon.")

left, right = st.columns(2)
with left:
    horizon = st.number_input("Forecast days", min_value=1, max_value=90, value=7)
with right:
    allow_negative = st.checkbox("Allow values below zero", value=False)

st.subheader("Input preview")
st.dataframe(history_frame.head(10), use_container_width=True)

save_model = st.checkbox("Save fitted model for reuse", value=True)
if st.button("Run forecast", type="primary", disabled=bool(feature_columns and future_upload is None)):
    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="prediction-ml-web-") as directory:
            input_path = Path(directory) / Path(history_upload.name).name
            input_path.write_bytes(history_upload.getvalue())
            arguments = [
                "forecast",
                "--input", str(input_path),
                "--date-column", date_column,
                "--target-column", target_column,
                "--horizon", str(int(horizon)),
                "--output-dir", str(OUTPUT_DIR),
                "--prediction-log", str(OUTPUT_DIR / "prediction_log.csv"),
            ]
            if feature_columns:
                future_path = Path(directory) / Path(future_upload.name).name
                future_path.write_bytes(future_upload.getvalue())
                arguments.extend(
                    ["--feature-columns", ",".join(feature_columns), "--future-features", str(future_path)]
                )
            if allow_negative:
                arguments.append("--allow-negative")
            if save_model:
                arguments.extend(["--save-model", str(OUTPUT_DIR / "model.joblib")])
            stdout = StringIO()
            stderr = StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                exit_code = run_cli(arguments)
            if exit_code:
                st.error(stderr.getvalue().strip() or stdout.getvalue().strip())
            else:
                forecast_frame = pd.read_csv(OUTPUT_DIR / "forecast.csv", parse_dates=["date"])
                metrics = json.loads((OUTPUT_DIR / "metrics.json").read_text(encoding="utf-8"))
                st.session_state["forecast_frame"] = forecast_frame
                st.session_state["forecast_metrics"] = metrics
                st.session_state["forecast_message"] = stdout.getvalue()
    except (OSError, ValueError, pd.errors.ParserError) as error:
        st.error(str(error))

if "forecast_frame" in st.session_state:
    forecast_frame = st.session_state["forecast_frame"]
    metrics = st.session_state["forecast_metrics"]
    st.subheader("Forecast results")
    if not metrics["model_beats_baselines"]:
        st.warning(
            "Ridge did not beat the best simple baseline "
            f"({metrics['best_baseline']}). Treat the model forecast cautiously."
        )
    metric_columns = st.columns(4)
    metric_columns[0].metric("Model MAE", f"{metrics['model_mae']:.3f}")
    metric_columns[1].metric("Model WAPE", f"{metrics['model_wape_percent']:.2f}%")
    metric_columns[2].metric("Best baseline", metrics["best_baseline"])
    metric_columns[3].metric("Rolling folds", str(metrics["evaluation_folds"]))
    st.line_chart(
        forecast_frame.set_index("date")["forecast"],
        height=320,
    )
    st.dataframe(forecast_frame, use_container_width=True)
    st.download_button(
        "Download forecast CSV",
        forecast_frame.to_csv(index=False).encode("utf-8"),
        file_name="forecast.csv",
        mime="text/csv",
    )
    with st.expander("Run details"):
        st.code(st.session_state.get("forecast_message", ""))
