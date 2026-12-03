"""Murska Sobota (Slovenia): what is happening now, and what the city could build or change.

The Slovenian pilot has no coordinates (its geo entities feed is empty), so
everything here works per counter, per station and per settlement:

- traffic now: the newest hours at each counter against the usual count for
  that weekday and hour (median over the history read);
- air now: each station on the European Air Quality Index;
- bike coverage: which settlements of the municipality have a docking station,
  matched by name (station names read "Municipality - Place");
- traffic and air: how PM10 moves with the hourly traffic, where both overlap;
- a plan: bike stations for settlements without one, peak-hour measures at
  the counters with the sharpest rush hours, and clean-air measures at the
  stations that break the EU limit most often.

Plain statistics (medians, shares, a correlation): nothing is fitted here.
The forecasts are the XGBoost models in app/ml/forecast.py.
"""
from __future__ import annotations

import unicodedata
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from app.analysis import air
from app.models import Plan, Recommendation

TZ = "Europe/Ljubljana"
TOWN = "Murska Sobota"


def fold(s) -> str:
    """Lower case without accents: 'Rakičan' -> 'rakican'."""
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().strip()


def _local(df: pd.DataFrame, t: str = "measured_at") -> pd.Series:
    return pd.to_datetime(df[t], utc=True, errors="coerce").dt.tz_convert(TZ)


# --------------------------------------------------------------------------- panels (hourly)

def hourly(df: pd.DataFrame, entity: str, value: str, how: str = "sum") -> pd.DataFrame:
    """One row per entity and hour: snapshot_at (UTC), entity, value. Air stations report at
    uneven moments, so their readings are averaged per hour."""
    if df is None or df.empty or not {entity, value, "measured_at"} <= set(df.columns):
        return pd.DataFrame(columns=["snapshot_at", entity, value])
    t = pd.to_datetime(df["measured_at"], utc=True, errors="coerce").dt.floor("h")
    v = pd.to_numeric(df[value], errors="coerce")
    g = pd.DataFrame({"snapshot_at": t, entity: df[entity].astype(str), value: v}).dropna()
    g = g.groupby(["snapshot_at", entity], as_index=False)[value].agg(how)
    return g.sort_values("snapshot_at", kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------- now

def traffic_now(df: pd.DataFrame) -> dict:
    """Newest hour per counter against the usual for that weekday type and hour."""
    p = hourly(df, "counter_id", "vehicles")
    if p.empty:
        return {}
    loc = p["snapshot_at"].dt.tz_convert(TZ)
    p["hour"], p["weekend"] = loc.dt.hour, loc.dt.day_of_week >= 5
    usual = p.groupby(["counter_id", "weekend", "hour"])["vehicles"].median()
    newest = p["snapshot_at"].max()
    rows = []
    for c, g in p.groupby("counter_id"):
        last = g[g["snapshot_at"] == g["snapshot_at"].max()].iloc[0]
        u = usual.get((c, last["weekend"], last["hour"]))
        day = g[g["snapshot_at"] > g["snapshot_at"].max() - pd.Timedelta(hours=24)]["vehicles"].sum()
        rows.append({"counter": c, "at": last["snapshot_at"], "now": float(last["vehicles"]),
                     "usual": float(u) if u is not None and pd.notna(u) else None, "last_24h": float(day),
                     "stale_h": (newest - last["snapshot_at"]).total_seconds() / 3600})
    per = pd.DataFrame(rows).sort_values("now", ascending=False)
    # typical day shape, weekdays vs weekends (vehicles per hour, all counters)
    tot = p.groupby(["snapshot_at"])["vehicles"].sum()
    tl = tot.index.tz_convert(TZ)
    shape = pd.DataFrame({"v": tot.values, "hour": tl.hour, "weekend": tl.day_of_week >= 5})
    prof = shape.groupby(["weekend", "hour"])["v"].mean().unstack(0)
    last48 = tot[tot.index > newest - pd.Timedelta(hours=48)]
    return {"newest": newest, "counters": per, "profile": prof, "last48": last48,
            "share": per.set_index("counter")["last_24h"] / max(per["last_24h"].sum(), 1)}


def air_now(df: pd.DataFrame) -> dict:
    """Each station's newest reading (within 3 h of the newest overall) with its index band."""
    if df is None or df.empty or "station_id" not in df:
        return {}
    t = pd.to_datetime(df["measured_at"], utc=True, errors="coerce")
    newest = t.max()
    recent = df[t > newest - pd.Timedelta(hours=3)]
    rt = t[recent.index]
    latest = recent.loc[rt.groupby(recent["station_id"]).idxmax()]
    rows = []
    for _, r in latest.iterrows():
        vals = {p: float(r[p]) for p in air.NAMES if p in r and pd.notna(r[p])}
        bands = {p: air.band(p, v) for p, v in vals.items()}
        b = air.worst(bands.values())
        driver = max((p for p in bands if bands[p]), key=lambda p: air.BANDS.index(bands[p]), default=None)
        rows.append({"station": str(r["station_id"]), "at": rt[r.name], "band": b, "driver": driver, **vals})
    st = pd.DataFrame(rows)
    if not st.empty:
        st["rank"] = st["band"].map(lambda b: air.BANDS.index(b) if b else -1)
        st = st.sort_values(["rank", "pm10" if "pm10" in st else "rank"], ascending=False)
    # city mean PM10 / PM2.5 per hour over the last 7 days, and per local day
    city = pd.DataFrame({c: pd.to_numeric(df[c], errors="coerce").groupby(t.dt.floor("h")).mean()
                         for c in ("pm10", "pm25") if c in df})
    week = city[city.index > newest - pd.Timedelta(days=7)]
    daily = pd.DataFrame({c: air.daily(df[c], df["measured_at"], TZ) for c in ("pm10", "pm25") if c in df})
    exceed = pd.Series(dtype=int)
    if "pm10" in df:
        d = df.groupby([df["station_id"].astype(str), t.dt.tz_convert(TZ).dt.date])["pm10"].mean().dropna()
        exceed = (d > air.EU_PM10_DAY).groupby(level=0).sum().sort_values(ascending=False)
        exceed.attrs["days"] = d.index.get_level_values(1).nunique()
    return {"newest": newest, "stations": st, "week": week, "daily": daily, "exceed": exceed}


def bikes_now(df: pd.DataFrame) -> dict:
    if df is None or df.empty or "docks" not in df:
        return {}
    muni = df["municipality"] if "municipality" in df else pd.Series(TOWN, index=df.index)
    by = df.groupby(muni.str.title())["docks"].agg(stations="count", docks="sum").sort_values("docks", ascending=False)
    return {"stations": df.sort_values("docks", ascending=False), "by_municipality": by,
            "total_docks": int(df["docks"].sum()), "median_docks": float(df["docks"].median())}


# --------------------------------------------------------------------------- bike coverage

def coverage(bikes: pd.DataFrame | None, settlements: pd.DataFrame | None,
             streets: pd.DataFrame | None) -> pd.DataFrame:
    """One row per settlement of the municipality: named streets, stations, docks.
    A station counts for a settlement when its place name contains the settlement's
    name; the town's other stations count for Murska Sobota itself."""
    names = []
    if settlements is not None and "settlement" in settlements:
        names = settlements["settlement"].dropna().astype(str).tolist()
    elif streets is not None and "settlement" in streets:
        names = sorted(streets["settlement"].dropna().astype(str).unique())
    if not names:
        return pd.DataFrame()
    out = pd.DataFrame({"settlement": names})
    if streets is not None and "settlement" in streets:
        n = streets["settlement"].astype(str).value_counts()
        out["streets"] = out["settlement"].map(n).fillna(0).astype(int)
    else:
        out["streets"] = 0
    if settlements is not None and "has_named_streets" in settlements:
        flag = settlements.set_index(settlements["settlement"].astype(str))["has_named_streets"]
        out["named_streets"] = out["settlement"].map(flag).fillna(False).astype(bool)
    out["stations"], out["docks"], out["station_names"] = 0, 0, ""
    if bikes is not None and "station" in bikes and len(bikes):
        muni = bikes["municipality"] if "municipality" in bikes else pd.Series(TOWN, index=bikes.index)
        in_town = bikes[muni.map(fold) == fold(TOWN)]
        keys = {fold(s): s for s in names if fold(s) != fold(TOWN)}
        for _, b in in_town.iterrows():
            place = fold(b["station"])
            hit = next((keys[k] for k in sorted(keys, key=len, reverse=True) if k in place), TOWN)
            i = out.index[out["settlement"] == hit]
            if len(i):
                out.loc[i, "stations"] += 1
                out.loc[i, "docks"] += int(b.get("docks", 0) or 0)
                out.loc[i, "station_names"] += ("; " if out.loc[i[0], "station_names"] else "") + str(b["station"])
    return out.sort_values(["stations", "streets"], ascending=[True, False]).reset_index(drop=True)


# --------------------------------------------------------------------------- traffic and air

def link(traffic: pd.DataFrame, air_df: pd.DataFrame) -> dict | None:
    """How hourly PM10 (mean of the stations) moves with hourly traffic (sum of the counters).
    Needs both feeds to overlap for 2 days or more; returns None otherwise."""
    tr = hourly(traffic, "counter_id", "vehicles").groupby("snapshot_at")["vehicles"].sum()
    if air_df is None or air_df.empty or "pm10" not in air_df:
        return None
    t = pd.to_datetime(air_df["measured_at"], utc=True, errors="coerce").dt.floor("h")
    pm = pd.to_numeric(air_df["pm10"], errors="coerce").groupby(t).mean()
    both = pd.concat({"traffic": tr, "pm10": pm}, axis=1, join="inner").dropna()
    info = {"traffic_to": tr.index.max() if len(tr) else None, "air_from": pm.index.min() if len(pm) else None,
            "hours": len(both)}
    if len(both) < 48:
        return info
    info["r"] = float(both["traffic"].corr(both["pm10"]))
    # same hours, 3 h later: particles build up after the traffic
    lag = pd.concat({"traffic": tr, "pm10": pm.shift(-3, freq="h")}, axis=1, join="inner").dropna()
    info["r_lag3"] = float(lag["traffic"].corr(lag["pm10"])) if len(lag) >= 48 else None
    hi = both["traffic"] >= both["traffic"].quantile(0.75)
    lo = both["traffic"] <= both["traffic"].quantile(0.25)
    info["pm10_busy"], info["pm10_quiet"] = float(both.loc[hi, "pm10"].mean()), float(both.loc[lo, "pm10"].mean())
    return info


# --------------------------------------------------------------------------- plan

def peaks(traffic: pd.DataFrame) -> pd.DataFrame:
    """Per counter: weekday rush-hour volume, share of the day in the busiest 2 hours, peak hour."""
    p = hourly(traffic, "counter_id", "vehicles")
    if p.empty:
        return pd.DataFrame()
    loc = p["snapshot_at"].dt.tz_convert(TZ)
    wd = p[loc.dt.day_of_week < 5].copy()
    wd["hour"] = loc[wd.index].dt.hour
    rows = []
    for c, g in wd.groupby("counter_id"):
        prof = g.groupby("hour")["vehicles"].mean()
        if len(prof) < 20 or prof.sum() <= 0:
            continue
        top2 = prof.nlargest(2)
        rows.append({"counter": c, "peak_hour": int(prof.idxmax()), "peak": float(prof.max()),
                     "daily": float(prof.sum()), "peak_share": float(top2.sum() / prof.sum()),
                     "peak_vs_mean": float(prof.max() / prof.mean())})
    return pd.DataFrame(rows).sort_values("peak_vs_mean", ascending=False) if rows else pd.DataFrame()


def plan(traffic: pd.DataFrame | None, air_df: pd.DataFrame | None, bikes: pd.DataFrame | None,
         settlements: pd.DataFrame | None, streets: pd.DataFrame | None, link_info: dict | None = None) -> Plan:
    recs: list[Recommendation] = []
    notes: list[str] = []

    # 1. bike stations for the settlements that have none
    cov = coverage(bikes, settlements, streets)
    if len(cov):
        without = cov[cov["stations"] == 0]
        top = max(int(cov["streets"].max()), 1)
        town = cov[cov["settlement"] == TOWN]
        near = (f"the nearest are the {int(town['stations'].iloc[0])} stations in {TOWN} town" if len(town) else "")
        for _, r in without[without["streets"] > 0].iterrows():
            recs.append(Recommendation(
                kind="new_bike_station", score=round(0.35 + 0.65 * r["streets"] / top, 3),
                title=f"Bike docking station in {r['settlement']}",
                detail=f"{r['streets']} named streets and no docking station; {near}. A station here links it to the "
                       "town's network for trips to work, school and the shops.",
                evidence={"streets": int(r["streets"]), "stations": 0}))
        small = without[without["streets"] == 0]
        if len(small):
            recs.append(Recommendation(
                kind="new_bike_station", score=0.3,
                title=f"Later: the {len(small)} villages with house numbers only",
                detail=", ".join(small["settlement"]) + " have no named streets, so they are smaller; one shared station "
                       "on the road to town, or bikes at the nearest bus stop, would serve them.",
                evidence={"streets": 0, "stations": 0, "settlements": len(small)}))
        served = cov[cov["stations"] > 0]
        notes.append(f"Bike coverage: {len(served)} of {len(cov)} settlements of the municipality have a docking station "
                     f"({', '.join(f'{s} {n}' for s, n in zip(served['settlement'], served['stations']))}).")
    elif bikes is not None:
        notes.append("Bike coverage needs the settlements or streets register as well as the docking stations.")

    # 2. peak-hour measures where the rush hour is sharpest
    pk = peaks(traffic) if traffic is not None else pd.DataFrame()
    if len(pk):
        city = pk["peak_vs_mean"].mean()
        for _, r in pk.iterrows():
            if r["peak_vs_mean"] < 1.4:
                continue
            recs.append(Recommendation(
                kind="peak_hour", score=round(float(min(1.0, (r["peak_vs_mean"] - 1) / 2)), 3),
                title=f"Rush-hour measures at counter {r['counter']} (peak at {r['peak_hour']:02d}:00)",
                detail=f"On weekdays {r['peak']:.0f} vehicles pass in the busiest hour, {r['peak_vs_mean']:.1f}× the hourly "
                       f"average (the counters average {city:.1f}×); the busiest two hours carry "
                       f"{100 * r['peak_share']:.0f}% of the day. Signal timing for the peak, a bus or bike alternative "
                       "for the same trips, or staggered start times at large employers and schools would flatten it.",
                evidence={"peak_hour": int(r["peak_hour"]), "peak": round(r["peak"], 1),
                          "peak_vs_mean": round(r["peak_vs_mean"], 2), "daily": round(r["daily"])}))

    # 3. clean-air measures where PM10 breaks the limit most often
    a = air_now(air_df) if air_df is not None else {}
    ex = a.get("exceed", pd.Series(dtype=int))
    days = ex.attrs.get("days", 0) if len(ex) else 0
    bad = ex[ex > 0]
    for st, n in bad.head(5).items():
        if not days:
            break
        rate = n / days
        recs.append(Recommendation(
            kind="clean_air", score=round(float(min(1.0, 0.3 + rate)), 3),
            title=f"Clean-air measures around air station {st}",
            detail=f"PM10 broke the EU daily limit ({air.EU_PM10_DAY} µg/m³) on {n} of {days} days; at that rate the "
                   f"{air.EU_PM10_DAYS} days a year the EU allows run out in {max(1, round(air.EU_PM10_DAYS / rate))} days.",
            evidence={"days_over": int(n), "days": int(days)}))
    if len(bad):
        notes.append(f"Clean air: {len(bad)} of {len(ex)} air stations broke the EU PM10 limit at least once in {days} days"
                     + (f" (the 5 worst are listed; also {', '.join(map(str, bad.index[5:]))})" if len(bad) > 5 else "")
                     + ". In the heating season the usual levers are replacing old wood stoves (with subsidies), "
                       "connecting homes to district heating, and fewer idling or through vehicles near the worst stations.")
    if link_info:
        if link_info.get("r") is not None:
            r = link_info["r"]
            busy, quiet = link_info["pm10_busy"], link_info["pm10_quiet"]
            head = (f"Traffic and PM10 over {link_info['hours']:,} shared hours: in the busiest quarter of traffic hours "
                    f"PM10 averages {busy:.0f} µg/m³, in the quietest {quiet:.0f} (correlation {r:+.2f}). ")
            if r >= 0.3:
                notes.append(head + "PM10 rises with traffic here, so cutting through traffic near the worst stations "
                                    "should lower it.")
            elif r > 0.1:
                notes.append(head + "PM10 rises only a little with traffic: traffic is a part of the problem, not most of it.")
            else:
                notes.append(head + "PM10 does not rise with traffic: it is highest at night, when traffic is lowest, which "
                                    "points to home heating and still night air. Clean-air measures should start with "
                                    "heating (old wood stoves, district heating), not with traffic.")
        elif link_info.get("traffic_to") is not None and link_info.get("air_from") is not None:
            notes.append(f"The traffic counters' newest data ({link_info['traffic_to']:%d %b}) ends before the air quality "
                         f"history read here starts ({link_info['air_from']:%d %b}), so how PM10 follows traffic cannot "
                         "be measured yet. Training (scripts/train.py) reads deeper history and measures it when both overlap.")
    return Plan(generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), recommendations=recs,
                notes=notes, map={})


def _r(v, n=1):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), n)
