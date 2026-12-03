"""Air quality yardsticks shared by the Cluj-Napoca and Murska Sobota air feeds.

- European Air Quality Index bands (European Environment Agency), per pollutant,
  in µg/m³, with the EEA's advice for the general public and sensitive groups.
- EU daily limit for PM10 (50 µg/m³, at most 35 days a year) and the WHO 2021
  daily guidelines (PM10 45, PM2.5 15 µg/m³).
"""
from __future__ import annotations

import pandas as pd

BANDS = ("good", "fair", "moderate", "poor", "very poor", "extremely poor")
# upper edge of each band but the last
EDGES = {
    "pm25": (10, 20, 25, 50, 75),
    "pm10": (20, 40, 50, 100, 150),
    "no2": (40, 90, 120, 230, 340),
    "o3": (50, 100, 130, 240, 380),
}
ADVICE = {
    "good": "Air quality is good: enjoy the usual outdoor activities.",
    "fair": "Enjoy the usual outdoor activities.",
    "moderate": "People with asthma, heart or lung conditions should consider less intense outdoor activity if they "
                "notice symptoms; everyone else can carry on as usual.",
    "poor": "Consider cutting down on intense outdoor activity, especially with symptoms; sensitive groups "
            "(asthma, heart or lung conditions, children, older people) should do so.",
    "very poor": "Cut down on physical activity outdoors; sensitive groups should avoid it.",
    "extremely poor": "Avoid physical activity outdoors.",
}
EU_PM10_DAY = 50        # µg/m³, daily mean; exceeded on at most 35 days a year
EU_PM10_DAYS = 35
WHO_DAY = {"pm10": 45, "pm25": 15}
NAMES = {"pm1": "PM1", "pm10": "PM10", "pm25": "PM2.5", "o3": "O₃", "no2": "NO₂"}


def band(pollutant: str, value) -> str | None:
    edges = EDGES.get(pollutant)
    if edges is None or value is None or pd.isna(value):
        return None
    for name, edge in zip(BANDS, edges):
        if value <= edge:
            return name
    return BANDS[-1]


def worst(bands) -> str | None:
    bands = [b for b in bands if b]
    return max(bands, key=BANDS.index) if bands else None


def daily(series: pd.Series, times: pd.Series, tz: str) -> pd.Series:
    """Daily means (local days) of a value."""
    day = pd.to_datetime(times, utc=True, errors="coerce").dt.tz_convert(tz).dt.date
    return pd.to_numeric(series, errors="coerce").groupby(day).mean().dropna()
