from __future__ import annotations

import pytest

from prediction_ml.data import load_daily_series, write_sample_csv


def write_csv(tmp_path, content: str):
    path = tmp_path / "input.csv"
    path.write_text(content, encoding="utf-8")
    return path


def test_load_daily_series_sorts_rows_by_date(tmp_path):
    path = write_csv(
        tmp_path,
        "date,demand\n2025-01-02,12\n2025-01-01,10\n",
    )

    series = load_daily_series(path)

    assert [date.strftime("%Y-%m-%d") for date in series.index] == [
        "2025-01-01",
        "2025-01-02",
    ]
    assert series.tolist() == [10, 12]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("demand\n10\n", "date"),
        ("date\n2025-01-01\n", "demand"),
        ("date,demand\nnot-a-date,10\n", "date"),
        (
            "date,demand\n2025-01-01,10\n2025-01-01,12\n",
            "duplicate",
        ),
        (
            "date,demand\n2025-01-01,10\n2025-01-03,12\n",
            "daily",
        ),
        ("date,demand\n2025-01-01,-1\n", "non-negative"),
        ("date,demand\n2025-01-01,NaN\n", "finite"),
        ("date,demand\n2025-01-01,inf\n", "finite"),
        ("date,demand\n", "empty"),
    ],
)
def test_load_daily_series_rejects_invalid_csv(tmp_path, content, message):
    path = write_csv(tmp_path, content)

    with pytest.raises(ValueError, match=message):
        load_daily_series(path)


def test_load_daily_series_accepts_custom_column_names(tmp_path):
    path = write_csv(
        tmp_path,
        "day,visitors\n2025-01-01,4\n2025-01-02,7\n",
    )

    series = load_daily_series(path, date_column="day", target_column="visitors")

    assert series.tolist() == [4, 7]


def test_write_sample_csv_creates_loadable_daily_data(tmp_path):
    path = tmp_path / "sample" / "sample_demand.csv"

    written_path = write_sample_csv(path, days=240)
    series = load_daily_series(written_path)

    assert written_path == path
    assert len(series) == 240
    assert series.index[0].strftime("%Y-%m-%d") == "2025-01-01"
    assert (series >= 0).all()
