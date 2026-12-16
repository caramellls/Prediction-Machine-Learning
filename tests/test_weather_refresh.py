from __future__ import annotations

from datetime import date
from io import StringIO
import json

import pytest

from scripts.refresh_jakarta_weather import fetch_daily_weather


class JsonResponse(StringIO):
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


def fake_opener(payload):
    def open_url(_url, timeout):
        assert timeout == 30
        return JsonResponse(json.dumps(payload))

    return open_url


def test_weather_refresh_parses_valid_daily_api_response():
    frame = fetch_daily_weather(
        start_date=date(2026, 1, 1),
        end_date=date(2026, 1, 2),
        opener=fake_opener(
            {
                "daily": {
                    "time": ["2026-01-01", "2026-01-02"],
                    "temperature_2m_mean": [27.1, 28.4],
                }
            }
        ),
    )

    assert frame.columns.tolist() == ["date", "temperature_c"]
    assert frame["temperature_c"].tolist() == [27.1, 28.4]


@pytest.mark.parametrize(
    "payload",
    [
        {"daily": {"time": ["2026-01-01", "2026-01-03"], "temperature_2m_mean": [27, 29]}},
        {"daily": {"time": ["2026-01-01", "2026-01-02"], "temperature_2m_mean": [27, None]}},
    ],
)
def test_weather_refresh_rejects_missing_days_and_values(payload):
    with pytest.raises(ValueError):
        fetch_daily_weather(
            start_date=date(2026, 1, 1),
            end_date=date(2026, 1, 2),
            opener=fake_opener(payload),
        )
