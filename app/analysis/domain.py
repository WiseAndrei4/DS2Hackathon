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

DOMAINS = [VEHICLES, BIKES, PARKING]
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
    df.attrs["snapshot"] = SNAPSHOT_COL not in df.columns
    df.attrs["optional"] = [c for c in df.columns if c.startswith(domain.optional_prefixes)] if domain.optional_prefixes else []
    df.attrs["no_correlation"] = [c for c in df.columns if c.startswith(domain.no_correlation)] if domain.no_correlation else []
    df.attrs["explained_missing"] = [c for c in df.columns if c.startswith(domain.explained_missing)] if domain.explained_missing else []
    df.attrs["no_segment"] = [c for c in df.columns if c in domain.derived_categories]
    df.attrs["roles"] = {c: r for c, r in domain.roles.items() if c in df.columns}
    return df
