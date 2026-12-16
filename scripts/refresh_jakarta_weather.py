"""Fetch and validate recent daily Jakarta weather history from Open-Meteo."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
import json
import math
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from zoneinfo import ZoneInfo

import pandas as pd


API_URL = "https://archive-api.open-meteo.com/v1/archive"
LATITUDE = -6.2088
LONGITUDE = 106.8456
PUBLICATION_DELAY_DAYS = 5


def fetch_daily_weather(
    *,
    start_date: date,
    end_date: date,
    latitude: float = LATITUDE,
    longitude: float = LONGITUDE,
    opener=urlopen,
) -> pd.DataFrame:
    """Return a fully validated `date,temperature_c` table from the public API."""
    query = urlencode(
        {
            "latitude": latitude,
            "longitude": longitude,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "daily": "temperature_2m_mean",
            "timezone": "Asia/Jakarta",
        }
    )
    with opener(f"{API_URL}?{query}", timeout=30) as response:
        payload = json.load(response)
    try:
        dates = pd.to_datetime(payload["daily"]["time"], errors="raise")
        values = pd.to_numeric(payload["daily"]["temperature_2m_mean"], errors="coerce")
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Open-Meteo response is missing daily weather values.") from error
    if len(dates) == 0 or len(dates) != len(values):
        raise ValueError("Open-Meteo returned an empty or misaligned daily series.")
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("Open-Meteo returned a missing or non-finite temperature.")
    frame = pd.DataFrame(
        {
            "date": pd.DatetimeIndex(dates).strftime("%Y-%m-%d"),
            "temperature_c": values.astype(float),
        }
    )
    index = pd.DatetimeIndex(pd.to_datetime(frame["date"]))
    expected = pd.date_range(start_date, end_date, freq="D")
    if not index.equals(expected):
        raise ValueError("Open-Meteo response contains duplicate dates or missing days.")
    return frame


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--days", type=int, default=730)
    parser.add_argument("--latitude", type=float, default=LATITUDE)
    parser.add_argument("--longitude", type=float, default=LONGITUDE)
    parser.add_argument(
        "--end-date",
        type=date.fromisoformat,
        help="last included date (default: Jakarta today minus the documented 5-day delay)",
    )
    args = parser.parse_args(argv)
    if args.days < 59:
        parser.error("--days must be at least 59 for the default rolling evaluation.")
    end_date = args.end_date or (
        datetime.now(ZoneInfo("Asia/Jakarta")).date()
        - timedelta(days=PUBLICATION_DELAY_DAYS)
    )
    start_date = end_date - timedelta(days=args.days - 1)
    try:
        frame = fetch_daily_weather(
            start_date=start_date,
            end_date=end_date,
            latitude=args.latitude,
            longitude=args.longitude,
        )
    except (OSError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False, float_format="%.2f")
    print(
        f"Saved {len(frame)} validated daily rows ({start_date} through {end_date}) "
        f"to {args.output.resolve()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
