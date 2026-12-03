"""Domain knowledge for the Cluj-Napoca (Romania pilot) mobility feeds.

The generic pipeline can't know that `locuri_libere` means "free spaces", that
`label` is a fleet number and not a measure, or that a live feed is a snapshot
and not a time series. This module adds that meaning:

- recognises a feed from its columns (works for the data plane endpoints and
  for the same assets pulled through the EDC connector),
- renames Romanian/opaque fields to plain English and sets units and roles,
- derives the measures a person actually asks about (occupancy %, minutes
  until a car park is full, empty bike stations, vehicles that went silent),
- adds feed-specific quality checks and headline insights.

Every derived column is recorded as a NormalizationStep (action "enrich").
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from app.analysis import air
from app.analysis.normalize import snake
from app.models import Insight, NormalizationStep, QualityIssue

LOCAL_TZ = ZoneInfo("Europe/Bucharest")
SNAPSHOT_COL = "snapshot_at"


@dataclass
class Domain:
    key: str
    title: str
    description: str
    signature: frozenset[str]                       # snake_case raw columns that identify the feed
    renames: dict[str, str]
    units: dict[str, str] = field(default_factory=dict)
    roles: dict[str, str] = field(default_factory=dict)   # semantic type overrides
    optional_prefixes: tuple[str, ...] = ()               # sparse-by-design columns
    no_correlation: tuple[str, ...] = ()                  # redundant/derived columns (prefixes)
    explained_missing: tuple[str, ...] = ()               # gaps a domain check already reports
    derived_categories: tuple[str, ...] = ("status",)     # computed from the numbers: no segment findings
    glossary: dict[str, str] = field(default_factory=dict)
    derive: Callable[[pd.DataFrame, pd.Timestamp], list[NormalizationStep]] | None = None
    checks: Callable[[pd.DataFrame], list[QualityIssue]] | None = None
    insights: Callable[[pd.DataFrame], list[Insight]] | None = None
    timeseries: bool = False   # a history the provider keeps (not a live snapshot): time analysis applies

    def matches(self, columns) -> bool:
        return self.signature <= {snake(c) for c in columns}


# --------------------------------------------------------------------------- helpers

def latest(df: pd.DataFrame) -> pd.DataFrame:
    """For a history dataset, the most recent snapshot; otherwise the frame itself."""
    if SNAPSHOT_COL in df.columns and df[SNAPSHOT_COL].notna().any():
        return df[df[SNAPSHOT_COL] == df[SNAPSHOT_COL].max()]
    return df


def _utc(s: pd.Series) -> pd.Series:
    s = pd.to_datetime(s, errors="coerce")
    return s.dt.tz_localize("UTC") if s.dt.tz is None else s.dt.tz_convert("UTC")


def _names(s: pd.Series, n: int = 5) -> str:
    vals = [str(v) for v in s.dropna().tolist()]
    more = f" and {len(vals) - n} more" if len(vals) > n else ""
    return ", ".join(vals[:n]) + more


def _step(col: str, detail: str) -> NormalizationStep:
    return NormalizationStep(column=col, action="enrich", detail=detail)


# --------------------------------------------------------------------------- vehicles

def _plural(word: str, n: int = 2) -> str:
    w = word.lower()
    return w if n == 1 else (w + "es" if w.endswith(("s", "x")) else w + "s")


GTFS_MODES = {0: "Tram", 1: "Metro", 2: "Rail", 3: "Bus", 4: "Ferry", 11: "Trolleybus", 800: "Trolleybus"}
FRESH_MIN, OFFLINE_MIN = 5, 60


def _vehicles_derive(df: pd.DataFrame, now: pd.Timestamp) -> list[NormalizationStep]:
    steps = []
    if "mode" in df:
        df["mode"] = df["mode"].map(lambda v: GTFS_MODES.get(int(v), f"Type {int(v)}") if pd.notna(v) else None)
        steps.append(_step("mode", "GTFS vehicle type codes translated (0 tram, 3 bus, 11 trolleybus)"))
    for c, yes in (("bike_accessible", "BIKE_ACCESSIBLE"), ("wheelchair_accessible", "WHEELCHAIR_ACCESSIBLE")):
        if c in df and not pd.api.types.is_bool_dtype(df[c]):
            df[c] = df[c].map(lambda v, yes=yes: str(v).upper() == yes if pd.notna(v) else None)
            steps.append(_step(c, f"'{yes}' / '...INACCESSIBLE' converted to true/false"))
    if "last_report" in df:
        ref = _utc(df[SNAPSHOT_COL]) if SNAPSHOT_COL in df else now
        age = (ref - _utc(df["last_report"])).dt.total_seconds() / 60
        df["minutes_since_report"] = age.clip(lower=0).round(1)
        speed = df["speed"] if "speed" in df else pd.Series(np.nan, index=df.index)
        df["status"] = np.select(
            [age.isna(), age > OFFLINE_MIN, age > FRESH_MIN, speed > 0],
            ["unknown", "offline", "late report", "moving"], default="stopped")
        steps.append(_step("minutes_since_report", "added: minutes since the vehicle last reported its position"))
        steps.append(_step("status", f"added: moving / stopped (reported in the last {FRESH_MIN} min), "
                                     f"late report (up to {OFFLINE_MIN} min), offline (longer)"))
        if "route_id" in df:
            df["in_service"] = df["route_id"].notna() & (df["status"] != "offline")
            steps.append(_step("in_service", "added: assigned to a route and reporting"))
    return steps


def _vehicles_checks(df: pd.DataFrame) -> list[QualityIssue]:
    df = latest(df)
    out = []
    if "status" in df:
        off = df[df["status"] == "offline"]
        if len(off):
            oldest = off["last_report"].min()
            out.append(QualityIssue(
                severity="warning" if len(off) / len(df) > 0.05 else "info", check="stale_positions",
                column="last_report", affected_rows=len(off),
                message=f"{len(off)} vehicles ({100 * len(off) / len(df):.0f}%) have not reported for over an hour "
                        f"(oldest: {pd.Timestamp(oldest):%Y-%m-%d}). Their positions are not current."))
    if "route_id" in df:
        no_route = int(df["route_id"].isna().sum())
        if no_route:
            out.append(QualityIssue(severity="info", check="no_route", column="route_id", affected_rows=no_route,
                                    message=f"{no_route} vehicles have no route assigned (depot, transfer or out of "
                                            "service); route and trip are empty for them, as expected"))
        if "trip_id" in df:
            gap = int((df["route_id"].notna() & df["trip_id"].isna()).sum())
            if gap:
                out.append(QualityIssue(severity="warning", check="missing", column="trip_id", affected_rows=gap,
                                        message=f"{gap} vehicles have a route but no trip, so their direction is unknown"))
    if "speed" in df:
        fast = int((df["speed"] > 90).sum())
        if fast:
            out.append(QualityIssue(severity="warning", check="range", column="speed", affected_rows=fast,
                                    message=f"{fast} vehicles report a speed above 90 km/h, unlikely in city traffic"))
    return out


def _vehicles_insights(df: pd.DataFrame) -> list[Insight]:
    df = latest(df)
    out = []
    if "in_service" not in df or "mode" not in df:
        return out
    live = df[df["in_service"]]
    if len(live):
        by_mode = live["mode"].value_counts()
        moving = int((live["status"] == "moving").sum())
        out.append(Insight(
            kind="status", score=1.0, columns=["mode", "in_service", "status"],
            title=f"{len(live)} vehicles in service right now",
            detail=", ".join(f"{n} {_plural(m, n)}" for m, n in by_mode.items())
                   + f". {moving} are moving, {len(live) - moving} are stopped (at stops, in traffic or at a terminus)."))
        if "wheelchair_accessible" in live:
            acc = live.groupby("mode")["wheelchair_accessible"].mean().mul(100).round()
            worst = acc.idxmin()
            out.append(Insight(
                kind="accessibility", score=0.85, columns=["mode", "wheelchair_accessible"],
                title=f"{100 * live['wheelchair_accessible'].mean():.0f}% of vehicles in service are wheelchair accessible",
                detail="By type: " + ", ".join(f"{m} {v:.0f}%" for m, v in acc.items())
                       + f". Lowest for {_plural(worst)}."))
        if "route_id" in live:
            top = live["route_id"].value_counts().head(3)
            out.append(Insight(
                kind="status", score=0.6, columns=["route_id"],
                title="Routes with the most vehicles running",
                detail=", ".join(f"route {int(r) if float(r).is_integer() else r} ({n})" for r, n in top.items()) + "."))
        mv = live[live["status"] == "moving"]
        if len(mv) >= 5 and "speed" in mv:
            sp = mv.groupby("mode")["speed"].median()
            out.append(Insight(
                kind="status", score=0.55, columns=["mode", "speed"],
                title=f"Moving vehicles travel at a median {mv['speed'].median():.0f} km/h",
                detail="By type: " + ", ".join(f"{m} {v:.0f} km/h" for m, v in sp.items()) + "."))
    off = df[df["status"] == "offline"]
    if len(off):
        out.append(Insight(
            kind="data_freshness", score=0.7, columns=["status", "last_report"],
            title=f"{len(off)} vehicles are offline",
            detail=f"No position for over an hour (fleet numbers {_names(off.get('vehicle_number', off.index.to_series()))}). "
                   "They are probably parked in a depot or their tracker is off."))
    return out


VEHICLES = Domain(
    key="vehicles",
    title="Public transport vehicles (live)",
    description="Live GPS positions of the Cluj-Napoca public transport fleet (buses, trolleybuses, trams): "
                "route, trip, speed and accessibility of every vehicle.",
    signature=frozenset({"vehicle_type", "wheelchair_accessible", "route_id", "latitude"}),
    renames={"id": "vehicle_id", "label": "vehicle_number", "vehicle_type": "mode", "timestamp": "last_report"},
    units={"speed": "km/h", "minutes_since_report": "min"},
    roles={"vehicle_id": "identifier", "vehicle_number": "identifier", "route_id": "identifier",
           "trip_id": "identifier", "mode": "categorical", "status": "categorical"},
    no_correlation=("minutes_since_report",),
    explained_missing=("route_id", "trip_id"),
    glossary={"vehicle_number": "fleet number painted on the vehicle", "route_id": "line number",
              "trip_id": "route and direction (0 or 1)", "mode": "GTFS route type"},
    derive=_vehicles_derive, checks=_vehicles_checks, insights=_vehicles_insights,
)


# --------------------------------------------------------------------------- bike stations

def _bikes_derive(df: pd.DataFrame, now: pd.Timestamp) -> list[NormalizationStep]:
    need = {"bikes_available", "free_docks"}
    if not need <= set(df.columns):
        return []
    broken = df["docks_out_of_service"] if "docks_out_of_service" in df else 0
    df["total_docks"] = df["bikes_available"] + df["free_docks"] + broken
    usable = df["bikes_available"] + df["free_docks"]
    df["fill_pct"] = (100 * df["bikes_available"] / usable.replace(0, np.nan)).round(1)
    active = df["is_active"].fillna(True).astype(bool) if "is_active" in df else pd.Series(True, index=df.index)
    df["status"] = np.select(
        [~active, df["total_docks"] == 0, df["bikes_available"] == 0, df["free_docks"] == 0,
         df["bikes_available"] <= 2],
        ["inactive", "no data", "empty", "full", "almost empty"], default="ok")
    return [_step("total_docks", "added: bikes + free docks + docks out of service"),
            _step("fill_pct", "added: share of usable docks that hold a bike"),
            _step("status", "added: empty (no bikes), full (no free dock), almost empty (2 or fewer bikes), ok, "
                            "no data (the station reports 0 docks)")]


def _bikes_checks(df: pd.DataFrame) -> list[QualityIssue]:
    df = latest(df)
    out = []
    if "is_active" in df:
        n = int((df["is_active"] == False).sum())  # noqa: E712
        if n:
            out.append(QualityIssue(severity="info", check="inactive", column="is_active", affected_rows=n,
                                    message=f"{n} stations are marked inactive"))
    if "status" in df:
        nd = df[df["status"] == "no data"]
        if len(nd):
            out.append(QualityIssue(severity="warning", check="no_live_data", column="total_docks", affected_rows=len(nd),
                                    message=f"{len(nd)} active stations report 0 docks in total, so they are probably "
                                            "offline, not empty: " + _names(nd.get("station", nd.index.to_series()))))
    if {"docks_out_of_service", "total_docks"} <= set(df.columns):
        bad = df[df["docks_out_of_service"] > 0.25 * df["total_docks"]]
        if len(bad):
            out.append(QualityIssue(severity="warning", check="maintenance", column="docks_out_of_service",
                                    affected_rows=len(bad),
                                    message=f"{len(bad)} stations have more than a quarter of their docks out of service: "
                                            + _names(bad.get("station", bad.index.to_series()))))
    return out


def _bikes_insights(df: pd.DataFrame) -> list[Insight]:
    df = latest(df)
    if "status" not in df:
        return []
    out = []
    active = df[~df["status"].isin(["inactive", "no data"])]
    name = lambda d: d["station"] if "station" in d else d.index.to_series()  # noqa: E731
    out.append(Insight(
        kind="status", score=1.0, columns=["bikes_available", "free_docks"],
        title=f"{int(active['bikes_available'].sum())} bikes available across {len(active)} active stations",
        detail=f"{int(active['free_docks'].sum())} free docks to return a bike. "
               f"The system is {100 * active['bikes_available'].sum() / max(1, (active['bikes_available'] + active['free_docks']).sum()):.0f}% full."))
    for st, word, score in (("empty", "have no bikes", 0.95), ("full", "have no free dock to return a bike", 0.9),
                            ("almost empty", "have 2 bikes or fewer", 0.7)):
        d = active[active["status"] == st]
        if len(d):
            out.append(Insight(kind="status", score=score, columns=["station", "status"],
                               title=f"{len(d)} stations {word}", detail=_names(name(d), 8) + "."))
    if "docks_out_of_service" in active and active["docks_out_of_service"].sum() > 0:
        top = active.nlargest(3, "docks_out_of_service")
        out.append(Insight(
            kind="maintenance", score=0.65, columns=["docks_out_of_service"],
            title=f"{int(active['docks_out_of_service'].sum())} docks are out of service",
            detail="Most at " + ", ".join(f"{s} ({int(n)})" for s, n in zip(name(top), top["docks_out_of_service"])) + "."))
    return out


BIKES = Domain(
    key="bikes",
    title="Bike-sharing stations (live)",
    description="Live state of the Cluj-Napoca bike-sharing stations: bikes available, free docks and docks "
                "out of service per station.",
    signature=frozenset({"nr_porti_cu_bicicleta", "nr_porti_fara_bicicleta"}),
    renames={"id": "station_id", "statie": "station", "nr_porti_cu_bicicleta": "bikes_available",
             "nr_porti_fara_bicicleta": "free_docks", "nr_porti_service": "docks_out_of_service"},
    units={"fill_pct": "%"},
    roles={"station_id": "identifier", "station": "identifier", "status": "categorical"},
    no_correlation=("total_docks", "fill_pct"),
    explained_missing=("fill_pct",),
    glossary={"statie": "station", "nr_porti_cu_bicicleta": "docks holding a bike",
              "nr_porti_fara_bicicleta": "empty docks", "nr_porti_service": "docks under maintenance"},
    derive=_bikes_derive, checks=_bikes_checks, insights=_bikes_insights,
)


# --------------------------------------------------------------------------- parking

def _parking_renames(columns) -> dict[str, str]:
    r = {"denumire": "car_park", "capacitate": "capacity", "locuri_libere": "free_spaces",
         "lat": "latitude", "lon": "longitude", "detalii_actualizare": "updated_at"}
    for w in (5, 10, 15):
        r[f"detalii_in{w}min"] = f"entries_{w}min"
        r[f"detalii_out{w}min"] = f"exits_{w}min"
    for c in columns:  # zone_<kind>_capacitate / zone_<kind>_locuri_libere
        if c.startswith("zone_"):
            r[c] = c.replace("_capacitate", "_capacity").replace("_locuri_libere", "_free")
    return r


def _parking_derive(df: pd.DataFrame, now: pd.Timestamp) -> list[NormalizationStep]:
    if not {"capacity", "free_spaces"} <= set(df.columns):
        return []
    cap = df["capacity"].replace(0, np.nan)
    df["occupancy_pct"] = (100 * (cap - df["free_spaces"]) / cap).clip(0, 100).round(1)
    steps = [_step("occupancy_pct", "added: share of spaces taken")]
    if {"entries_15min", "exits_15min"} <= set(df.columns):
        df["net_inflow_15min"] = df["entries_15min"] - df["exits_15min"]
        rate = df["net_inflow_15min"] / 15
        df["minutes_to_full"] = (df["free_spaces"] / rate).where((rate > 0) & (df["free_spaces"] > 0)).round(0)
        steps += [_step("net_inflow_15min", "added: cars in minus cars out over the last 15 min"),
                  _step("minutes_to_full", "added: estimated minutes until full at the last 15 min rate "
                                           "(only for car parks that are filling up)")]
    occ = df["occupancy_pct"]
    df["status"] = np.select([df["free_spaces"].isna(), occ >= 99, occ >= 90, occ >= 70],
                             ["no live data", "full", "almost full", "busy"], default="available")
    steps.append(_step("status", "added: full (99%+), almost full (90%+), busy (70%+), available, no live data"))
    return steps


def _parking_checks(df: pd.DataFrame) -> list[QualityIssue]:
    df = latest(df)
    out = []
    if "free_spaces" in df:
        nd = df[df["free_spaces"].isna()]
        if len(nd):
            out.append(QualityIssue(severity="warning", check="no_live_data", column="free_spaces",
                                    affected_rows=len(nd),
                                    message=f"{len(nd)} car parks send no occupancy ('NA'): "
                                            + _names(nd.get("car_park", nd.index.to_series()))))
        over = int((df["free_spaces"] > df["capacity"]).sum())
        if over:
            out.append(QualityIssue(severity="critical", check="range", column="free_spaces", affected_rows=over,
                                    message=f"{over} car parks report more free spaces than their capacity"))
    if "updated_at" in df and df["updated_at"].notna().any():
        upd = pd.to_datetime(df["updated_at"], errors="coerce")
        if upd.dt.tz is None:
            upd = upd.dt.tz_localize(LOCAL_TZ, ambiguous="NaT", nonexistent="NaT")
        ref = _utc(df[SNAPSHOT_COL]).max() if SNAPSHOT_COL in df else pd.Timestamp.now(tz="UTC")
        age = (ref - upd.dt.tz_convert("UTC")).dt.total_seconds() / 60
        stale = int((age > 30).sum())
        if stale:
            out.append(QualityIssue(severity="warning", check="stale_data", column="updated_at", affected_rows=stale,
                                    message=f"{stale} car parks were last updated more than 30 minutes ago"))
    return out


def _parking_insights(df: pd.DataFrame) -> list[Insight]:
    df = latest(df)
    if "occupancy_pct" not in df:
        return []
    out = []
    live = df[df["free_spaces"].notna()]
    name = lambda d: d["car_park"] if "car_park" in d else d.index.to_series()  # noqa: E731
    if len(live):
        free, cap = live["free_spaces"].sum(), live["capacity"].sum()
        out.append(Insight(
            kind="status", score=1.0, columns=["free_spaces", "capacity"],
            title=f"{int(free)} of {int(cap)} spaces free ({100 * (cap - free) / cap:.0f}% occupied)",
            detail=f"Across the {len(live)} car parks that report live data."
                   + (f" {len(df) - len(live)} more send no data." if len(df) > len(live) else "")))
        full = live[live["status"].isin(["full", "almost full"])]
        if len(full):
            out.append(Insight(
                kind="status", score=0.95, columns=["car_park", "occupancy_pct"],
                title=f"{len(full)} car parks are full or almost full",
                detail=", ".join(f"{n} ({o:.0f}%)" for n, o in zip(name(full), full["occupancy_pct"])) + "."))
        best = live.nlargest(3, "free_spaces")
        out.append(Insight(
            kind="recommendation", score=0.9, columns=["car_park", "free_spaces"],
            title=f"Most free spaces: {name(best).iloc[0]}",
            detail=", ".join(f"{n} ({int(f)} free)" for n, f in zip(name(best), best["free_spaces"])) + "."))
        if "minutes_to_full" in live:
            soon = live[live["minutes_to_full"].notna() & (live["minutes_to_full"] <= 120)].nsmallest(3, "minutes_to_full")
            if len(soon):
                out.append(Insight(
                    kind="forecast", score=0.9, columns=["car_park", "minutes_to_full"],
                    title=f"{name(soon).iloc[0]} could be full in about {int(soon['minutes_to_full'].iloc[0])} min",
                    detail="At the last 15 minutes' rate of cars in minus cars out: "
                           + ", ".join(f"{n} ~{int(m)} min" for n, m in zip(name(soon), soon["minutes_to_full"]))
                           + ". A short-term estimate, not a forecast model."))
        zones = [c for c in df.columns if c.startswith("zone_") and c.endswith("_free")]
        if zones:
            parts = []
            for c in zones:
                cap_c = c[: -len("_free")] + "_capacity"
                if cap_c in df and df[c].notna().any():
                    kind = c[len("zone_"): -len("_free")].replace("_", " ")
                    parts.append(f"{kind}: {int(df[c].sum())}/{int(df[cap_c].sum())} free")
            if parts:
                where = _names(name(df[df[zones].notna().any(axis=1)]))
                out.append(Insight(kind="status", score=0.6, columns=zones,
                                   title="Special spaces", detail=f"At {where}: " + "; ".join(parts) + "."))
    return out


PARKING = Domain(
    key="parking",
    title="Car parks (live)",
    description="Live occupancy of Cluj-Napoca public car parks: capacity, free spaces, cars in/out over the "
                "last 5/10/15 minutes and, for some, reserved zones (disabled, bus, electric, taxi).",
    signature=frozenset({"capacitate", "locuri_libere"}),
    renames={},  # computed from the columns, see _parking_renames
    units={"occupancy_pct": "%", "minutes_to_full": "min"},
    roles={"car_park": "categorical", "status": "categorical"},
    optional_prefixes=("zone_",),
    no_correlation=("entries_5min", "entries_10min", "exits_5min", "exits_10min", "zone_", "free_spaces",
                    "net_inflow_15min", "minutes_to_full"),
    explained_missing=("free_spaces", "entries_", "exits_", "occupancy_pct", "net_inflow_15min", "minutes_to_full"),
    glossary={"denumire": "name", "capacitate": "capacity", "locuri_libere": "free spaces",
              "detalii.inXmin / outXmin": "cars that entered / left in the last X minutes",
              "actualizare": "last update (local time)"},
    derive=_parking_derive, checks=_parking_checks, insights=_parking_insights,
)

# =========================================================================== Cluj-Napoca air quality

def _air_derive(df: pd.DataFrame, now: pd.Timestamp) -> list[NormalizationStep]:
    """Long rows (sensor, time, type, value) of a single pollutant -> one column named after it."""
    if not {"type", "value"} <= set(df.columns):
        return []
    types = df["type"].dropna().astype(str).str.lower().str.replace(".", "", regex=False).unique()
    if len(types) != 1:
        return []
    pol = types[0]
    df[pol] = pd.to_numeric(df["value"], errors="coerce")
    sensors = [f"{v:g}" if isinstance(v, float) else str(v) for v in df["sensor_id"].dropna().unique()] \
        if "sensor_id" in df else []
    for c in [c for c in ("type", "value", "sensor_id") if c in df]:
        del df[c]
    note = (f", sensor id {sensors[0]} dropped (the provider's code for the city-wide average)"
            if len(sensors) == 1 else "")
    return [NormalizationStep(column=pol, action="reshape",
                              detail=f"every row is {air.NAMES.get(pol, pol)}: 'value' became '{pol}' and 'type' was "
                                     f"dropped{note}")]


def _air_checks(df: pd.DataFrame) -> list[QualityIssue]:
    t = _time_col(df)
    if not t:
        return []
    ts = _utc(df[t])
    out = []
    age = pd.Timestamp(datetime.now(timezone.utc)) - ts.max()
    if age > pd.Timedelta(days=2):
        out.append(QualityIssue(severity="warning", check="stale_data", column=t, affected_rows=len(df),
                                message=f"The newest day is {ts.max().tz_convert(LOCAL_TZ):%Y-%m-%d}, {age.days} days ago: "
                                        "the provider has not published newer values"))
    days = ts.dt.tz_convert(LOCAL_TZ).dt.normalize()
    expected = pd.date_range(days.min(), days.max(), freq="D")
    missing = len(expected) - days.nunique()
    if missing > 0:
        out.append(QualityIssue(severity="info", check="gaps", column=t, affected_rows=missing,
                                message=f"{missing} days between the first and the last have no value"))
    return out


def _air_insights(df: pd.DataFrame) -> list[Insight]:
    t = _time_col(df)
    pol = next((p for p in ("pm10", "pm25", "no2", "o3") if p in df), None)
    if not t or not pol:
        return []
    name = air.NAMES[pol]
    s = pd.Series(pd.to_numeric(df[pol], errors="coerce").values,
                  index=_utc(df[t]).dt.tz_convert(LOCAL_TZ).dt.date).dropna()
    s = s.groupby(level=0).mean()
    if s.empty:
        return []
    out = []
    last_day, last = s.index[-1], s.iloc[-1]
    b = air.band(pol, last)
    who = air.WHO_DAY.get(pol)
    out.append(Insight(
        kind="status", score=1.0, columns=[t, pol],
        title=f"{name} on {last_day:%d %b}: {last:.0f} µg/m³ ({b} on the European Air Quality Index)",
        detail=f"Daily mean for Cluj-Napoca as a whole. "
               + (f"The WHO guideline is {who} µg/m³" if who else "")
               + (f" and the EU limit {air.EU_PM10_DAY} µg/m³. " if pol == "pm10" else ". ") + air.ADVICE[b]))
    if pol == "pm10":
        over, over_who = s[s > air.EU_PM10_DAY], s[s > air.WHO_DAY["pm10"]]
        out.append(Insight(
            kind="status", score=0.9, columns=[pol],
            title=(f"PM10 broke the EU daily limit on {len(over)} of {len(s)} days" if len(over)
                   else f"PM10 stayed under the EU daily limit on all {len(s)} days"),
            detail=f"The EU allows {air.EU_PM10_DAYS} such days a year. The stricter WHO guideline "
                   f"({air.WHO_DAY['pm10']} µg/m³) was passed on {len(over_who)} days. "
                   f"Worst day: {s.idxmax():%d %b} ({s.max():.0f} µg/m³)."))
    if len(s) >= 28:
        a, b0 = s.iloc[-14:].mean(), s.iloc[-28:-14].mean()
        if b0 and abs(a - b0) / b0 >= 0.1:
            out.append(Insight(kind="trend", score=0.85, columns=[t, pol],
                               title=f"{name} {'rose' if a > b0 else 'fell'} {abs(100 * (a - b0) / b0):.0f}% over the last two weeks",
                               detail=f"{a:.0f} µg/m³ a day on average, against {b0:.0f} in the two weeks before."))
        month = s.groupby([pd.Timestamp(d).strftime("%B %Y") for d in s.index], sort=False).mean()
        if len(month) >= 2:
            out.append(Insight(kind="trend", score=0.8, columns=[t, pol],
                               title=f"{name} by month: " + ", ".join(f"{m} {v:.0f}" for m, v in month.items()) + " µg/m³",
                               detail="Particle pollution usually climbs into winter, when homes are heated and the air "
                                      "near the ground mixes less."))
    if len(s) >= 21:
        wd = s[[d.weekday() < 5 for d in s.index]].mean()
        we = s[[d.weekday() >= 5 for d in s.index]].mean()
        if wd and abs(we - wd) / wd >= 0.08:
            out.append(Insight(kind="seasonality", score=0.75, columns=[t, pol],
                               title=f"{name} is {abs(100 * (we - wd) / wd):.0f}% {'lower' if we < wd else 'higher'} at weekends",
                               detail=f"{wd:.0f} µg/m³ on weekdays against {we:.0f} at weekends"
                                      + (": weekday traffic is a likely part of it." if we < wd else ".")))
        run, best, end = 0, 0, None
        for d, v in s.items():
            run = run + 1 if v > air.WHO_DAY.get(pol, 1e9) * 0.66 else 0
            if run > best:
                best, end = run, d
        if best >= 3:
            out.append(Insight(kind="anomaly", score=0.7, columns=[t, pol],
                               title=f"Longest polluted spell: {best} days in a row up to {end:%d %b}",
                               detail=f"Each day above {air.WHO_DAY.get(pol, 0) * 0.66:.0f} µg/m³, two thirds of the "
                                      "WHO guideline. Spells like this come with still, cold weather."))
    return out


CLUJ_AIR = Domain(
    key="air",
    title="Air quality (Cluj-Napoca)",
    description="Daily particulate matter (PM10) for Cluj-Napoca as a whole, as kept by the provider.",
    signature=frozenset({"sensor_id", "stamp", "type", "value"}),
    renames={"stamp": "measured_at"},
    units={p: "µg/m³" for p in ("pm10", "pm25", "no2", "o3")},
    glossary={"stamp": "the day measured", "value": "the daily mean concentration", "type": "the pollutant",
              "sensorId": "-1 = the city-wide average"},
    derive=_air_derive, checks=_air_checks, insights=_air_insights, timeseries=True,
)


# =========================================================================== Murska Sobota (Slovenia pilot)

SI = "Murska Sobota"
SI_TZ = "Europe/Ljubljana"


def _time_col(df: pd.DataFrame) -> str | None:
    return "measured_at" if "measured_at" in df and df["measured_at"].notna().any() else None


def _last_day(df: pd.DataFrame) -> pd.DataFrame:
    """Rows from the 24 h before the newest reading (the feeds are long hourly histories)."""
    t = _time_col(df)
    if not t:
        return df
    ts = _utc(df[t])
    return df[ts > ts.max() - pd.Timedelta(hours=24)]


def _si_stale(df: pd.DataFrame, what: str) -> list[QualityIssue]:
    """The provider keeps serving its history after a sensor stops: say how old the newest reading is."""
    t = _time_col(df)
    if not t:
        return []
    newest = _utc(df[t]).max()
    age = pd.Timestamp(datetime.now(timezone.utc)) - newest
    if age < pd.Timedelta(days=2):
        return []
    return [QualityIssue(severity="warning", check="stale_data", column=t, affected_rows=len(df),
                         message=f"The newest {what} is from {newest:%Y-%m-%d %H:%M} UTC, {age.days} days ago: "
                                 "the provider has not published newer data, so the findings describe that period")]


def _si_traffic_checks(df: pd.DataFrame) -> list[QualityIssue]:
    t = _time_col(df)
    if not t or "counter_id" not in df:
        return []
    ts = _utc(df[t])
    last = ts.groupby(df["counter_id"]).max()
    silent = last[last < ts.max() - pd.Timedelta(hours=24)]
    out = _si_stale(df, "traffic count")
    if len(silent):
        out.append(QualityIssue(severity="warning", check="stale_data", column="counter_id", affected_rows=len(silent),
                                message=f"{len(silent)} traffic counters sent nothing in the last 24 hours of the data "
                                        f"(counters {_names(silent.index.to_series())})"))
    neg = int((df["vehicles"] < 0).sum()) if "vehicles" in df else 0
    if neg:
        out.append(QualityIssue(severity="critical", check="range", column="vehicles", affected_rows=neg,
                                message=f"{neg} hourly counts are negative"))
    return out


def _local(df: pd.DataFrame, t: str) -> pd.Series:
    return _utc(df[t]).dt.tz_convert(SI_TZ)


def _pct(a: float, b: float) -> str:
    return f"{100 * (a - b) / b:+.0f}%" if b else "n/a"


def _si_traffic_insights(df: pd.DataFrame) -> list[Insight]:
    t = _time_col(df)
    if not t or not {"counter_id", "vehicles"} <= set(df.columns):
        return []
    out = []
    loc = _local(df, t)
    day = loc.dt.date
    daily = df.groupby(day)["vehicles"].sum()
    hours_per_day = df.groupby(day)[t].nunique()
    full = daily[hours_per_day >= 0.9 * hours_per_day.max()]  # leave out days the data cuts in half
    last_day = _last_day(df)
    per = last_day.groupby("counter_id")["vehicles"].sum().sort_values(ascending=False)
    newest = loc.max()
    if len(per):
        same = [d for d in full.index if d.weekday() == newest.weekday() and d != newest.date()]
        usual = float(full.loc[same].median()) if same else None
        total = float(per.sum())
        cmp = (f", {_pct(total, usual)} against a typical {newest:%A} ({usual:,.0f})" if usual else "")
        out.append(Insight(
            kind="status", score=1.0, columns=["counter_id", "vehicles"],
            title=f"{total:,.0f} vehicles passed the {len(per)} counters in the 24 hours to {newest:%a %d %b %H:00}{cmp}",
            detail="Per counter: " + ", ".join(f"counter {c} {n:,.0f} ({100 * n / total:.0f}%)" for c, n in per.items())
                   + ". These are the newest hours the provider has published."))
    weekday = loc.dt.day_of_week < 5
    prof = df[weekday].groupby(loc[weekday].dt.hour)["vehicles"].mean()
    if len(prof) >= 20:
        am, pm = prof.loc[5:11], prof.loc[12:20]
        night = prof.loc[[h for h in prof.index if h < 5]]
        out.append(Insight(
            kind="seasonality", score=0.9, columns=[t, "vehicles"],
            title=f"Weekday rush hours: {int(am.idxmax()):02d}:00 in the morning and {int(pm.idxmax()):02d}:00 in the afternoon",
            detail=f"{am.max():.0f} and {pm.max():.0f} vehicles per hour per counter on average, against "
                   f"{night.mean():.0f} at night (local time)."))
    if len(full) >= 14:
        wd = full[[d.weekday() < 5 for d in full.index]].mean()
        we = full[[d.weekday() >= 5 for d in full.index]].mean()
        by_dow = full.groupby([pd.Timestamp(d).day_name() for d in full.index]).mean()
        out.append(Insight(
            kind="seasonality", score=0.8, columns=[t, "vehicles"],
            title=f"Weekends carry {100 * (wd - we) / wd:.0f}% less traffic than weekdays" if we < wd
            else f"Weekends are busier than weekdays ({_pct(we, wd)})",
            detail=f"{wd:,.0f} vehicles a day on weekdays, {we:,.0f} on weekends (all counters). "
                   f"Busiest day: {by_dow.idxmax()} ({by_dow.max():,.0f}); quietest: {by_dow.idxmin()} ({by_dow.min():,.0f})."))
        last7, prev7 = full.iloc[-7:].mean(), full.iloc[-14:-7].mean()
        if prev7:
            ch = (last7 - prev7) / prev7
            if abs(ch) >= 0.03:
                out.append(Insight(kind="trend", score=0.75, columns=[t, "vehicles"],
                                   title=f"Traffic {'rose' if ch > 0 else 'fell'} {abs(100 * ch):.0f}% in the last week of data",
                                   detail=f"{last7:,.0f} vehicles a day on average, against {prev7:,.0f} the week before."))
    return out


SI_TRAFFIC = Domain(
    key="si_traffic",
    title="Traffic counts (Murska Sobota)",
    description=f"Hourly vehicle counts from the traffic counters of {SI}, Slovenia. "
                "The newest readings are read from the provider's full history.",
    signature=frozenset({"entity_id", "count"}),
    renames={"entity_id": "counter_id", "count": "vehicles", "time": "measured_at"},
    units={"vehicles": "vehicles/h"},
    roles={"counter_id": "categorical"},
    glossary={"entity_id": "the traffic counter", "count": "vehicles that passed in the hour"},
    checks=_si_traffic_checks, insights=_si_traffic_insights, timeseries=True,
)

POLLUTANTS = ("pm1", "pm10", "pm25", "o3", "no2")
AIR_MAX = 1000         # µg/m³: hourly values above this are sensor faults (worst smog episodes stay far below)


def _si_air_derive(df: pd.DataFrame, now: pd.Timestamp) -> list[NormalizationStep]:
    steps, bad = [], {}
    for p in POLLUTANTS:
        if p in df:
            v = pd.to_numeric(df[p], errors="coerce")
            mask = (v < 0) | (v > AIR_MAX)
            if mask.any():
                bad[p] = int(mask.sum())
                df.loc[mask, p] = np.nan
    if bad:
        df.attrs["implausible"] = bad
        steps.append(NormalizationStep(
            column=", ".join(bad), action="clean",
            detail=f"removed {sum(bad.values())} impossible readings (below 0 or above {AIR_MAX} µg/m³, "
                   "sensor faults): " + ", ".join(f"{p} {n}" for p, n in bad.items())))
    return steps


def _si_air_checks(df: pd.DataFrame) -> list[QualityIssue]:
    out = _si_stale(df, "air quality reading")
    bad = df.attrs.get("implausible") or {}
    if bad:
        out.append(QualityIssue(severity="warning", check="range", column=", ".join(bad), affected_rows=sum(bad.values()),
                                message=f"{sum(bad.values())} readings were impossible (above {AIR_MAX} µg/m³ or "
                                        "negative) and were left out of the analysis"))
    return out


def _si_air_insights(df: pd.DataFrame) -> list[Insight]:
    t = _time_col(df)
    if not t or "station_id" not in df:
        return []
    out = []
    loc = _local(df, t)
    newest_t = _utc(df[t]).max()
    recent = df[_utc(df[t]) > newest_t - pd.Timedelta(hours=3)]  # stations report at different moments
    latest = recent.loc[_utc(recent[t]).groupby(recent["station_id"]).idxmax()]
    rows = []
    for _, r in latest.iterrows():
        bands = {p: air.band(p, r.get(p)) for p in air.EDGES if p in r}
        b = air.worst(bands.values())
        if b:
            p = max((p for p in bands if bands[p]), key=lambda p: air.BANDS.index(bands[p]))
            rows.append((air.BANDS.index(b), b, r["station_id"], p, r[p]))
    if rows:
        rows.sort(reverse=True)
        b = rows[0][1]
        counts = pd.Series([x[1] for x in rows]).value_counts()
        out.append(Insight(
            kind="status", score=1.0, columns=["station_id", "pm10", "pm25"],
            title=f"Air quality now: {b} at the worst station ({rows[0][2]}, {air.NAMES[rows[0][3]]} {rows[0][4]:.0f} µg/m³)",
            detail=f"At {newest_t.tz_convert(SI_TZ):%d %b %H:%M}, on the European Air Quality Index: "
                   + ", ".join(f"{n} station{'s' if n > 1 else ''} {k}" for k, n in counts.items()) + ". "
                   + air.ADVICE[b]))
    if "pm10" in df and df["pm10"].notna().any():
        daily = df.groupby([df["station_id"], loc.dt.date])["pm10"].mean().dropna()
        over = daily[daily > air.EU_PM10_DAY]
        days = daily.index.get_level_values(1).nunique()
        if len(daily):
            by_st = over.groupby(level=0).size().sort_values(ascending=False)
            worst = (f" Most often at station {by_st.index[0]} ({by_st.iloc[0]} of {days} days); worst day: station "
                     f"{over.idxmax()[0]} on {over.idxmax()[1]:%d %b} ({over.max():.0f} µg/m³).") if len(over) else ""
            out.append(Insight(
                kind="status", score=0.95, columns=["pm10"],
                title=(f"PM10 broke the EU daily limit on {len(over)} station-days in {days} days" if len(over)
                       else f"PM10 stayed under the EU daily limit for {days} days"),
                detail=f"The limit is a daily mean of {air.EU_PM10_DAY} µg/m³, allowed on at most "
                       f"{air.EU_PM10_DAYS} days a year per station.{worst}"))
        mean = df.groupby("station_id")["pm10"].mean().dropna().sort_values()
        if len(mean) >= 3:
            out.append(Insight(
                kind="segment", score=0.8, columns=["station_id", "pm10"],
                title=f"Dirtiest air at station {mean.index[-1]}, cleanest at station {mean.index[0]}",
                detail=f"Average PM10 {mean.iloc[-1]:.0f} against {mean.iloc[0]:.0f} µg/m³ over the period; "
                       f"the middle station averages {mean.median():.0f}."))
        hour = df.groupby(loc.dt.hour)["pm10"].mean()
        if len(hour) >= 20:
            pk, low = int(hour.idxmax()), int(hour.idxmin())
            out.append(Insight(
                kind="seasonality", score=0.85, columns=[t, "pm10"],
                title=f"PM10 is highest around {pk:02d}:00 and lowest around {low:02d}:00",
                detail=f"{hour.max():.0f} against {hour.min():.0f} µg/m³ on average (local time). "
                       + ("An evening peak in the heating season usually points to home heating, wood stoves "
                          "especially, on top of traffic." if 17 <= pk <= 23 or pk <= 2 else
                          "A peak in the rush hours points to traffic." if pk in (7, 8, 9, 16, 17, 18) else "")))
        city = daily.groupby(level=1).mean()
        if len(city) >= 6:
            k = min(7, len(city) // 2)
            a, b = city.iloc[-k:].mean(), city.iloc[-2 * k:-k].mean()
            if b and abs(a - b) / b >= 0.1:
                out.append(Insight(kind="trend", score=0.8, columns=[t, "pm10"],
                                   title=f"PM10 {'rose' if a > b else 'fell'} {abs(100 * (a - b) / b):.0f}% over the last {k} days",
                                   detail=f"{a:.0f} µg/m³ a day on average across the stations, against {b:.0f} in the {k} days before."))
    if "pm25" in df and df["pm25"].notna().any():
        d25 = df.groupby([df["station_id"], loc.dt.date])["pm25"].mean().dropna()
        share = (d25 > air.WHO_DAY["pm25"]).mean()
        out.append(Insight(kind="status", score=0.8, columns=["pm25"],
                           title=f"PM2.5 was above the WHO daily guideline on {100 * share:.0f}% of station-days",
                           detail=f"The WHO guideline is {air.WHO_DAY['pm25']} µg/m³ as a daily mean; these fine particles "
                                  "go deepest into the lungs."))
    return out


SI_AIR = Domain(
    key="si_air",
    title="Air quality (Murska Sobota)",
    description=f"Air quality measurements from the stations of {SI}, Slovenia: particulate matter "
                "(PM1, PM10, PM2.5), ozone and nitrogen dioxide.",
    signature=frozenset({"entity_id", "pm10", "no2"}),
    renames={"entity_id": "station_id", "time": "measured_at"},
    units={p: "µg/m³" for p in POLLUTANTS},
    roles={"station_id": "categorical"},
    optional_prefixes=POLLUTANTS,           # each station measures only some pollutants
    explained_missing=POLLUTANTS,
    glossary={"pm1 / pm10 / pm25": "particles smaller than 1 / 10 / 2.5 micrometres",
              "o3": "ozone", "no2": "nitrogen dioxide", "entity_id": "the measuring station"},
    derive=_si_air_derive, checks=_si_air_checks, insights=_si_air_insights, timeseries=True,
)


def _si_bikes_derive(df: pd.DataFrame, now: pd.Timestamp) -> list[NormalizationStep]:
    if "station" not in df:
        return []
    parts = df["station"].astype(str).str.split(r"\s+-\s+", n=1, expand=True)
    if parts.shape[1] < 2:
        return []
    df["municipality"] = parts[0].str.strip().str.title()
    df["station"] = parts[1].str.strip().where(parts[1].notna(), df["station"])
    return [_step("municipality", "added: municipality, split off the station name ('Municipality - Place')")]


def _si_bikes_insights(df: pd.DataFrame) -> list[Insight]:
    if "docks" not in df:
        return []
    out = [Insight(kind="status", score=1.0, columns=["docks"],
                   title=f"{len(df)} bike docking stations with {int(df['docks'].sum())} docks in total",
                   detail=f"Most have {int(df['docks'].mode().iloc[0])} docks; the smallest has {int(df['docks'].min())}.")]
    if "municipality" in df:
        by = df.groupby("municipality")["docks"].agg(["count", "sum"]).sort_values("count", ascending=False)
        out.append(Insight(kind="status", score=0.8, columns=["municipality"],
                           title=f"Stations in {len(by)} municipalities",
                           detail=", ".join(f"{m} {int(r['count'])} ({int(r['sum'])} docks)" for m, r in by.iterrows()) + "."))
    return out


SI_BIKES = Domain(
    key="si_bikes",
    title="Bike hire docking stations (Murska Sobota)",
    description=f"The bike hire docking stations of the {SI} region, Slovenia, and the number of docks at each.",
    signature=frozenset({"total_slot_number"}),
    renames={"id": "station_id", "name": "station", "total_slot_number": "docks", "totalSlotNumber": "docks"},
    roles={"station_id": "identifier", "station": "identifier", "municipality": "categorical"},
    derived_categories=("municipality",),
    glossary={"totalSlotNumber": "docks at the station", "name": "municipality - place"},
    derive=_si_bikes_derive, insights=_si_bikes_insights,
)


def _count_by(df: pd.DataFrame, col: str, what: str) -> list[Insight]:
    if col not in df:
        return []
    by = df[col].value_counts()
    return [Insight(kind="status", score=0.9, columns=[col], title=f"{len(df)} {what} in {len(by)} {col}s",
                    detail="Most: " + ", ".join(f"{k} ({n})" for k, n in by.head(5).items()) + ".")]


STREET_TYPES = {"ulica": "street", "cesta": "road", "trg": "square", "naselje": "housing estate", "pot": "lane",
                "park": "park", "nabrežje": "embankment", "breg": "bank", "polje": "field", "ploščad": "plaza"}


def _si_streets_derive(df: pd.DataFrame, now: pd.Timestamp) -> list[NormalizationStep]:
    if "street" not in df:
        return []
    words = df["street"].astype(str).str.lower().str.split()
    df["street_type"] = words.map(lambda ws: next((STREET_TYPES[w] for w in ws if w in STREET_TYPES), "other (a name only)"))
    return [_step("street_type", "added: street type, from the Slovenian word in the name (ulica = street, cesta = road, "
                                 "trg = square, naselje = housing estate, pot = lane)")]


def _si_streets_insights(df: pd.DataFrame) -> list[Insight]:
    out = _count_by(df, "settlement", "streets")
    if "street_type" in df:
        by = df["street_type"].value_counts()
        word = {v: k for k, v in STREET_TYPES.items()}
        out.append(Insight(kind="segment", score=0.75, columns=["street_type"],
                           title="Street types: " + ", ".join(f"{n} {k}" + (f" ({word[k]})" if k in word else "")
                                                              for k, n in by.items()),
                           detail="From the Slovenian word in each name; 'other' are names without one."))
        town = df[df["settlement"] == SI] if "settlement" in df else df
        named = town["street"].astype(str).str.contains(r"\b(?:[Uu]lica|[Cc]esta|[Tt]rg)\s+[A-ZČŠŽ]", regex=True)
        if named.any():
            out.append(Insight(kind="status", score=0.6, columns=["street"],
                               title=f"{int(named.sum())} of {SI}'s streets are named after a person",
                               detail="E.g. " + ", ".join(town.loc[named, "street"].astype(str).head(4)) + "."))
    return out


SI_STREETS = Domain(
    key="si_streets",
    title="Streets (Murska Sobota)",
    description=f"The street register of {SI}, Slovenia: every street and the settlement it belongs to.",
    signature=frozenset({"naziv", "naselje"}),
    renames={"id": "street_id", "naziv": "street", "naselje": "settlement"},
    roles={"street_id": "identifier", "street": "identifier", "settlement": "categorical"},
    glossary={"naziv": "name", "naselje": "settlement"},
    derived_categories=("street_type",),
    derive=_si_streets_derive, insights=_si_streets_insights,
)


def _si_settlements_insights(df: pd.DataFrame) -> list[Insight]:
    if "has_named_streets" not in df:
        return []
    yes = df[df["has_named_streets"] == True]  # noqa: E712
    return [Insight(kind="status", score=0.9, columns=["settlement", "has_named_streets"],
                    title=f"{len(df)} settlements, {len(yes)} with named streets",
                    detail="With named streets: " + _names(yes.get("settlement", yes.index.to_series()), 8)
                           + ". The others use house numbers only.")]


SI_SETTLEMENTS = Domain(
    key="si_settlements",
    title="Settlements (Murska Sobota)",
    description=f"The settlements of the municipality of {SI}, Slovenia, and whether they have named streets.",
    signature=frozenset({"naziv", "ulice"}),
    renames={"id": "settlement_id", "naziv": "settlement", "ulice": "has_named_streets"},
    roles={"settlement_id": "identifier", "settlement": "identifier"},
    glossary={"naziv": "name", "ulice": "has named streets (otherwise house numbers only)"},
    insights=_si_settlements_insights,
)

SI_DISTRICTS = Domain(
    key="si_districts",
    title="City districts (Murska Sobota)",
    description=f"The city districts (četrtne skupnosti) of {SI}, Slovenia.",
    signature=frozenset({"naziv"}),
    renames={"id": "district_id", "naziv": "district"},
    roles={"district_id": "identifier", "district": "identifier"},
    glossary={"naziv": "name"},
    insights=lambda df: ([Insight(kind="status", score=0.9, columns=["district"], title=f"{len(df)} city districts",
                                  detail=_names(df["district"], 10) + ".")] if "district" in df else []),
)

# Order matters: detect() takes the first match, so the narrower signatures come first.
DOMAINS = [VEHICLES, BIKES, PARKING, CLUJ_AIR, SI_TRAFFIC, SI_AIR, SI_BIKES, SI_STREETS, SI_SETTLEMENTS, SI_DISTRICTS]
BY_KEY = {d.key: d for d in DOMAINS}


def detect(columns) -> Domain | None:
    return next((d for d in DOMAINS if d.matches(columns)), None)


def apply(df: pd.DataFrame, domain: Domain, units: dict, steps: list[NormalizationStep],
          now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Rename, derive and annotate a normalized frame in place of the generic result."""
    now = now or pd.Timestamp(datetime.now(timezone.utc))
    renames = _parking_renames(df.columns) if domain is PARKING else domain.renames
    renames = {k: v for k, v in renames.items() if k in df.columns and k != v}
    if renames:
        df = df.rename(columns=renames)
        for k, v in renames.items():
            units[v] = units.pop(k, None)
        steps.append(_step("*", "fields renamed to plain English: "
                                + ", ".join(f"{k} -> {v}" for k, v in renames.items())))
    if domain.derive:
        steps.extend(domain.derive(df, now))
    for c, u in domain.units.items():
        if c in df:
            units[c] = u
    if SNAPSHOT_COL in df:  # history: time axis first, so the generic time analysis uses it
        df = df[[SNAPSHOT_COL] + [c for c in df.columns if c != SNAPSHOT_COL]]
        df = df.sort_values(SNAPSHOT_COL, kind="stable").reset_index(drop=True)
    df.attrs["domain"] = domain.key
    df.attrs["snapshot"] = SNAPSHOT_COL not in df.columns and not domain.timeseries
    df.attrs["optional"] = [c for c in df.columns if c.startswith(domain.optional_prefixes)] if domain.optional_prefixes else []
    df.attrs["no_correlation"] = [c for c in df.columns if c.startswith(domain.no_correlation)] if domain.no_correlation else []
    df.attrs["explained_missing"] = [c for c in df.columns if c.startswith(domain.explained_missing)] if domain.explained_missing else []
    df.attrs["no_segment"] = [c for c in df.columns if c in domain.derived_categories]
    df.attrs["roles"] = {c: r for c, r in domain.roles.items() if c in df.columns}
    return df
