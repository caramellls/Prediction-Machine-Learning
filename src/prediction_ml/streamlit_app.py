"""Optional local Streamlit interface for daily forecasts."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import tempfile

import pandas as pd
import streamlit as st

from prediction_ml.cli import main as run_cli
from prediction_ml.data import load_daily_series
from prediction_ml.evaluation import MIN_SPLITS
from prediction_ml.model import MIN_TRAINING_ROWS


SUPPORTED_SUFFIXES = [".csv", ".tsv", ".tab", ".json", ".jsonl", ".ndjson", ".xlsx"]
OUTPUT_DIR = Path("outputs/streamlit")
RESULT_STATE_KEYS = (
    "forecast_frame",
    "forecast_history",
    "forecast_metrics",
    "forecast_result_signature",
)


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
        return pd.read_json(BytesIO(payload), lines=True)
    if suffix == ".xlsx":
        return pd.read_excel(BytesIO(payload), sheet_name=0, engine="openpyxl")
    raise ValueError(f"Unsupported input format: {suffix}")


def _upload_signature(upload: object | None) -> str | None:
    if upload is None:
        return None
    name = str(getattr(upload, "name", "upload.csv"))
    payload = getattr(upload, "getvalue")()
    return sha256(name.encode("utf-8") + b"\0" + payload).hexdigest()


def _clear_results() -> None:
    for key in RESULT_STATE_KEYS:
        st.session_state.pop(key, None)


def _minimum_daily_rows(horizon: int) -> int:
    return 28 + MIN_TRAINING_ROWS + MIN_SPLITS * horizon


def _friendly_error(message: str, horizon: int) -> str:
    detail = message.lower().replace("error:", "").strip()
    if "evaluation folds" in detail or "complete training rows" in detail:
        return (
            f"Data belum cukup. Untuk prediksi {horizon} hari, siapkan minimal "
            f"{_minimum_daily_rows(horizon)} hari data harian berurutan."
        )
    if "duplicate dates" in detail:
        return "Ada tanggal yang tercatat lebih dari sekali. Sisakan satu baris untuk setiap tanggal."
    if "complete daily sequence" in detail or "without gaps" in detail:
        return "Tanggal harus berurutan tanpa hari yang kosong. Lengkapi data yang hilang terlebih dahulu."
    if "invalid date" in detail or "invalid timestamp" in detail:
        return "Kolom tanggal berisi tanggal yang tidak dikenali. Periksa format tanggalnya."
    if "missing required column" in detail:
        return "Kolom yang dipilih tidak ditemukan di file. Periksa kembali pilihan kolomnya."
    if "finite numeric values" in detail or "must contain finite numeric values" in detail:
        return "Kolom nilai harus berisi angka dan tidak boleh memiliki sel kosong."
    if "non-negative" in detail:
        return "Ada nilai negatif. Aktifkan opsi nilai negatif jika jenis data ini memang bisa minus."
    if "future feature" in detail or "future features" in detail:
        return "File faktor tambahan belum cocok dengan tanggal prediksi atau kolom yang dipilih."
    if "empty" in detail:
        return "File tidak berisi data. Pilih file yang memiliki baris data."
    return "Prediksi belum bisa dibuat. Periksa format file, kolom tanggal dan nilai, serta kelengkapan datanya."


def _number_label(value: float, decimals: int = 1) -> str:
    formatted = f"{value:,.{decimals}f}"
    return formatted.replace(",", "_").replace(".", ",").replace("_", ".")


def _column_label(name: str) -> str:
    known_labels = {
        "date": "Tanggal",
        "demand": "Permintaan",
        "temperature_c": "Suhu (°C)",
        "price": "Harga",
        "units_sold": "Jumlah terjual",
        "unit_cost": "Biaya per unit",
        "promotion": "Promo",
        "holiday": "Hari libur",
        "workingday": "Hari kerja",
        "stock": "Stok",
    }
    if name.lower() in known_labels:
        return known_labels[name.lower()]
    return " ".join(part.capitalize() for part in name.replace("-", "_").split("_"))


def _baseline_label(name: str) -> str:
    return {
        "last_value": "nilai terakhir",
        "seasonal_naive": "pola 7 hari terakhir",
    }.get(name, "tebakan sederhana")


def _forecast_chart_data(
    history: pd.Series,
    forecast_frame: pd.DataFrame,
    *,
    history_window: int = 120,
) -> pd.DataFrame:
    recent_history = history.tail(history_window)
    chart = pd.DataFrame(
        {
            "Tanggal": recent_history.index.strftime("%d/%m/%Y").tolist()
            + pd.to_datetime(forecast_frame["date"]).dt.strftime("%d/%m/%Y").tolist(),
            "Data aktual": recent_history.to_numpy(dtype=float).tolist()
            + [None] * len(forecast_frame),
            "Prediksi": [None] * (len(recent_history) - 1)
            + [float(recent_history.iloc[-1])]
            + forecast_frame["forecast"].astype(float).tolist(),
        }
    )
    return chart


def _chart_spec(chart_data: pd.DataFrame, value_label: str) -> dict[str, object]:
    values = pd.concat(
        [chart_data["Data aktual"], chart_data["Prediksi"]], ignore_index=True
    ).dropna()
    low = float(values.min())
    high = float(values.max())
    span = high - low
    padding = max(span * 0.1, abs(low) * 0.01, 0.1)
    if span == 0:
        padding = max(abs(low) * 0.05, 1.0)
    return {
        "legend": {"top": 8},
        "grid": {"left": 60, "right": 24, "bottom": 70, "containLabel": True},
        "dataset": {"source": chart_data},
        "xAxis": {
            "type": "category",
            "axisLabel": {"rotate": 35, "hideOverlap": True},
        },
        "yAxis": {
            "type": "value",
            "name": value_label,
            "min": low - padding,
            "max": high + padding,
            "scale": True,
            "axisLabel": {"formatter": "%.1f"},
        },
        "tooltip": {"trigger": "axis", "valueFormatter": "%.1f"},
        "series": [
            {
                "type": "line",
                "name": "Data aktual",
                "encode": {"x": "Tanggal", "y": "Data aktual"},
                "connectNulls": False,
                "showSymbol": False,
            },
            {
                "type": "line",
                "name": "Prediksi",
                "encode": {"x": "Tanggal", "y": "Prediksi"},
                "connectNulls": False,
                "showSymbol": True,
                "symbolSize": 7,
            },
        ],
    }


def _display_forecast_results() -> None:
    forecast_frame = st.session_state["forecast_frame"]
    history = st.session_state["forecast_history"]
    metrics = st.session_state["forecast_metrics"]

    st.subheader("Hasil prediksi")
    if not metrics["model_beats_baselines"]:
        st.warning(
            "Dalam uji pada data lama, model ini lebih meleset daripada tebakan "
            f"sederhana ({_baseline_label(metrics['best_baseline'])}). "
            "Gunakan hasilnya dengan hati-hati."
        )

    with st.container(horizontal=True):
        st.metric("Rata-rata meleset model", _number_label(metrics["model_mae"]))
        st.metric(
            "Rata-rata meleset pembanding",
            _number_label(metrics[f"{metrics['best_baseline']}_mae"]),
            help=f"Pembanding sederhana terbaik: {_baseline_label(metrics['best_baseline'])}.",
        )
        st.metric("Meleset relatif", f"{_number_label(metrics['model_wape_percent'], 2)}%")

    st.caption(
        "Ukuran meleset dihitung dari pengujian pada bagian data historis. "
        "Angka ini bukan jaminan hasil di masa depan."
    )
    history_window = st.selectbox(
        "Rentang grafik (hari)",
        [30, 60, 120],
        index=1,
        format_func=lambda days: f"{days} hari terakhir",
        key="history_window",
    )
    chart_data = _forecast_chart_data(history, forecast_frame, history_window=history_window)
    st.echarts_chart(
        _chart_spec(chart_data, _column_label(str(history.name or "Nilai"))),
        height=380,
        alt="Data aktual harian diikuti nilai prediksi untuk tanggal berikutnya",
    )

    display_frame = forecast_frame.copy()
    display_frame["date"] = pd.to_datetime(display_frame["date"]).dt.strftime("%d/%m/%Y")
    display_frame["forecast"] = display_frame["forecast"].map(_number_label)
    display_frame = display_frame.rename(
        columns={
            "date": "Tanggal",
            "forecast": f"Perkiraan: {_column_label(str(history.name or 'Nilai'))}",
        }
    )
    st.dataframe(
        display_frame,
        hide_index=True,
        alt="Daftar nilai prediksi per tanggal",
    )
    st.download_button(
        "Unduh hasil sebagai CSV",
        forecast_frame.to_csv(index=False).encode("utf-8"),
        file_name="hasil_prediksi.csv",
        mime="text/csv",
    )


st.set_page_config(page_title="Prediksi harian", page_icon="📈", layout="wide")
st.title("Prediksi harian")
st.caption("Unggah data harian untuk melihat perkiraan dan hasil pengujiannya.")
st.info("Jaga data pribadi. Prediksi ini bukan alat untuk menilai orang.")
with st.expander("Privasi dan batas penggunaan"):
    st.write(
        "File diproses oleh komputer atau server tempat aplikasi berjalan. Jika aplikasi "
        "di-host, file dikirim ke server tersebut. Ganti nama, nomor HP, dan email "
        "dengan ID acak sebelum mengunggah. Jangan gunakan hasil untuk menilai kinerja "
        "atau kelayakan pelanggan maupun karyawan."
    )
st.warning("Peristiwa besar tidak otomatis diketahui model.")
with st.expander("Bagaimana promo dan hari libur memengaruhi prediksi?"):
    st.write(
        "Promo besar, Lebaran, dan libur akhir tahun hanya bisa dipertimbangkan jika "
        "informasinya ada pada data dan nilainya untuk tanggal mendatang diketahui atau "
        "diperkirakan. Tanpa faktor tersebut, model hanya mengikuti pola historis."
    )

history_upload = st.file_uploader(
    "File data historis",
    type=[suffix.removeprefix(".") for suffix in SUPPORTED_SUFFIXES],
    key="history_upload",
)
upload_signature = _upload_signature(history_upload)
if upload_signature != st.session_state.get("history_upload_signature"):
    _clear_results()
    st.session_state["history_upload_signature"] = upload_signature
if history_upload is None:
    _clear_results()
    st.code(
        "tanggal,nilai\n2026-01-01,120\n2026-01-02,135\n...",
        language="csv",
    )
    st.stop()

try:
    history_frame = _read_upload(history_upload)
except (ValueError, OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
    _clear_results()
    st.error("File tidak bisa dibaca. Periksa jenis file dan format isinya.")
    st.stop()

if history_frame.empty:
    _clear_results()
    st.error("File data kosong. Pilih file yang memiliki baris data.")
    st.stop()

columns = list(history_frame.columns)
date_column = st.selectbox(
    "Kolom tanggal", columns, index=0, format_func=_column_label
)
numeric_columns = [
    name
    for name in columns
    if name != date_column and pd.api.types.is_numeric_dtype(history_frame[name])
]
if not numeric_columns:
    _clear_results()
    st.error("File perlu memiliki kolom angka yang bisa diprediksi.")
    st.stop()
target_column = st.selectbox(
    "Nilai yang ingin diprediksi", numeric_columns, format_func=_column_label
)
feature_candidates = [name for name in numeric_columns if name != target_column]
if feature_candidates:
    feature_columns = st.multiselect(
        "Faktor tambahan yang diketahui",
        feature_candidates,
        format_func=_column_label,
        help=(
            "Contohnya promo, stok, atau tanda hari libur. Untuk faktor yang dipilih, "
            "nilai setiap tanggal prediksi perlu tersedia di file kedua."
        ),
    )
else:
    feature_columns = []
    st.caption("Tidak ada kolom faktor tambahan pada file ini.")
future_upload = None
if feature_columns:
    future_upload = st.file_uploader(
        "File nilai faktor untuk tanggal prediksi",
        type=[suffix.removeprefix(".") for suffix in SUPPORTED_SUFFIXES],
        key="future_features",
    )
    if future_upload is None:
        st.warning("Unggah nilai faktor untuk semua tanggal yang ingin diprediksi.")

with st.container(horizontal=True, vertical_alignment="bottom"):
    horizon = int(st.number_input("Jumlah hari prediksi", min_value=1, max_value=90, value=7))
    allow_negative = st.checkbox("Izinkan nilai negatif", value=False)
    save_model = st.checkbox("Simpan model lokal", value=True)

st.subheader("Pratinjau data")
preview_frame = history_frame.head(10).copy()
preview_dates = pd.to_datetime(preview_frame[date_column], errors="coerce")
if preview_dates.notna().all():
    preview_frame[date_column] = preview_dates.dt.strftime("%d/%m/%Y")
preview_frame = preview_frame.rename(columns={name: _column_label(str(name)) for name in preview_frame.columns})
st.dataframe(preview_frame, hide_index=True, alt="Sepuluh baris pertama dari file data")

future_signature = _upload_signature(future_upload)
run_signature = sha256(
    json.dumps(
        {
            "history": upload_signature,
            "date_column": date_column,
            "target_column": target_column,
            "horizon": horizon,
            "feature_columns": feature_columns,
            "future_features": future_signature,
            "allow_negative": allow_negative,
        },
        sort_keys=True,
    ).encode("utf-8")
).hexdigest()
if (
    "forecast_frame" in st.session_state
    and st.session_state.get("forecast_result_signature") != run_signature
):
    _clear_results()

if st.button(
    "Buat prediksi",
    type="primary",
    disabled=bool(feature_columns and future_upload is None),
):
    _clear_results()
    minimum_rows = _minimum_daily_rows(horizon)
    if len(history_frame) < minimum_rows:
        st.error(
            f"Data belum cukup. Untuk prediksi {horizon} hari, siapkan minimal "
            f"{minimum_rows} hari data harian berurutan. File ini memiliki "
            f"{len(history_frame)} baris."
        )
        st.stop()
    try:
        with tempfile.TemporaryDirectory(prefix="prediction-ml-web-") as directory:
            input_path = Path(directory) / Path(history_upload.name).name
            input_path.write_bytes(history_upload.getvalue())
            arguments = [
                "forecast",
                "--input", str(input_path),
                "--date-column", date_column,
                "--target-column", target_column,
                "--horizon", str(horizon),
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
                error_message = stderr.getvalue().strip() or stdout.getvalue().strip()
                st.error(_friendly_error(error_message, horizon))
            else:
                forecast_frame = pd.read_csv(OUTPUT_DIR / "forecast.csv", parse_dates=["date"])
                history = load_daily_series(
                    input_path,
                    date_column,
                    target_column,
                    enforce_non_negative=not allow_negative,
                )
                metrics = json.loads((OUTPUT_DIR / "metrics.json").read_text(encoding="utf-8"))
                st.session_state["forecast_frame"] = forecast_frame
                st.session_state["forecast_history"] = history
                st.session_state["forecast_metrics"] = metrics
                st.session_state["forecast_result_signature"] = run_signature
    except (OSError, ValueError, pd.errors.ParserError) as error:
        st.error(_friendly_error(str(error), horizon))

if "forecast_frame" in st.session_state:
    _display_forecast_results()
