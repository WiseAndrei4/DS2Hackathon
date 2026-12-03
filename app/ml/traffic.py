"""Public transport traffic by area, from the live vehicle positions.

The vehicle feed is ~100 KB per read, too big to keep every 5 minutes for a
week. Instead the recorder keeps, per ~1 km square, how many vehicles are in
service there, how many move and how fast. That is the time series the
traffic forecast and the lane planner learn from (a few KB per snapshot).
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from app.ml.geo import cell_center, cell_of

CELL_M = 1000
FRESH_S = 300   # a position older than this is not "now"


def summarize(records: list[dict], at: datetime) -> list[dict]:
    """Raw vehicle records (as served by the data plane) -> one row per area."""
    df = pd.DataFrame([r for r in records if isinstance(r, dict)])
    need = {"latitude", "longitude", "timestamp", "speed", "route_id"}
    if df.empty or not need <= set(df.columns):
        return []
    ts = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    age = (pd.Timestamp(at).tz_convert("UTC") - ts).dt.total_seconds()
    lat = pd.to_numeric(df["latitude"], errors="coerce")
    lon = pd.to_numeric(df["longitude"], errors="coerce")
    live = df[df["route_id"].notna() & age.between(-120, FRESH_S) & lat.notna() & lon.notna()].copy()
    if live.empty:
        return []
    live["speed"] = pd.to_numeric(live["speed"], errors="coerce")
    live["cell"] = cell_of(lat[live.index], lon[live.index], CELL_M).values
    out = []
    for cell, g in live.groupby("cell"):
        clat, clon = cell_center(cell, CELL_M)
        moving = g["speed"] > 0
        out.append({
            "cell": cell, "latitude": round(clat, 5), "longitude": round(clon, 5),
            "vehicles": int(len(g)),
            "moving": int(moving.sum()),
            "mean_speed": round(float(g["speed"].mean()), 1) if g["speed"].notna().any() else None,
            "moving_speed": round(float(g.loc[moving, "speed"].mean()), 1) if moving.any() else None,
            "routes": int(g["route_id"].nunique()),
        })
    return out


def from_snapshot(vehicles: pd.DataFrame) -> pd.DataFrame:
    """Same per-area table from a normalized live vehicles frame (no history needed)."""
    if vehicles.empty or "status" not in vehicles:
        return pd.DataFrame()
    live = vehicles[vehicles["in_service"] & vehicles["status"].isin(["moving", "stopped"])]
    if live.empty:
        return pd.DataFrame()
    live = live.assign(cell=cell_of(live["latitude"], live["longitude"], CELL_M).values)
    g = live.groupby("cell")
    out = pd.DataFrame({
        "vehicles": g.size(), "moving": g["speed"].apply(lambda s: int((s > 0).sum())),
        "mean_speed": g["speed"].mean().round(1),
        "moving_speed": g["speed"].apply(lambda s: s[s > 0].mean()).round(1),
        "routes": g["route_id"].nunique(),
    }).reset_index()
    centers = np.array([cell_center(c, CELL_M) for c in out["cell"]])
    out["latitude"], out["longitude"] = centers[:, 0], centers[:, 1]
    return out
