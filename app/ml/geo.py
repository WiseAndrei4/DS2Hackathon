"""Small geo helpers: distances, a metric grid over Cluj-Napoca, readable places."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

CENTER = (46.7701, 23.5897)          # Piata Unirii
M_PER_DEG_LAT = 111_320.0
M_PER_DEG_LON = M_PER_DEG_LAT * math.cos(math.radians(CENTER[0]))


def dist_m(lat1, lon1, lat2, lon2):
    """Haversine distance in metres; broadcasts over numpy arrays."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def pairwise_m(lat_a, lon_a, lat_b, lon_b) -> np.ndarray:
    """Distance matrix (len(a) x len(b)) in metres."""
    return dist_m(np.asarray(lat_a)[:, None], np.asarray(lon_a)[:, None],
                  np.asarray(lat_b)[None, :], np.asarray(lon_b)[None, :])


def cell_of(lat, lon, size_m: float) -> pd.Series:
    """Square grid cell id 'row_col' of about size_m x size_m."""
    r = np.floor((np.asarray(lat, dtype=float) - CENTER[0]) * M_PER_DEG_LAT / size_m).astype(int)
    c = np.floor((np.asarray(lon, dtype=float) - CENTER[1]) * M_PER_DEG_LON / size_m).astype(int)
    return pd.Series([f"{a}_{b}" for a, b in zip(r, c)])


def cell_center(cell: str, size_m: float) -> tuple[float, float]:
    r, c = (int(v) for v in cell.split("_"))
    return (CENTER[0] + (r + 0.5) * size_m / M_PER_DEG_LAT,
            CENTER[1] + (c + 0.5) * size_m / M_PER_DEG_LON)


def _bearing(lat1, lon1, lat2, lon2) -> str:
    dy = (lat2 - lat1) * M_PER_DEG_LAT
    dx = (lon2 - lon1) * M_PER_DEG_LON
    ang = (math.degrees(math.atan2(dx, dy)) + 360) % 360
    return ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"][
        int((ang + 22.5) // 45) % 8]


def describe_place(lat: float, lon: float, landmarks: list[tuple[str, float, float]]) -> str:
    """'about 600 m north-east of Piata Detunata', from the nearest named place."""
    if not landmarks:
        return f"{lat:.5f}, {lon:.5f}"
    d = [float(dist_m(lat, lon, la, lo)) for _, la, lo in landmarks]
    i = int(np.argmin(d))
    name, la, lo = landmarks[i]
    if d[i] < 120:
        return f"at {name}"
    dist = f"{d[i] / 1000:.1f} km" if d[i] >= 2000 else f"{int(round(d[i], -1))} m"
    return f"about {dist} {_bearing(la, lo, lat, lon)} of {name}"


def osm_link(lat: float, lon: float) -> str:
    return f"https://www.openstreetmap.org/?mlat={lat:.5f}&mlon={lon:.5f}#map=16/{lat:.5f}/{lon:.5f}"
