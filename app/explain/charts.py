"""Charts that go with each explanation (drawn by the web UI).

Each builder returns a list of plain chart specs:

    {"type": "bar",  "title", "unit", "items": [{"label", "value", "note"?}], "vertical"?: bool}
    {"type": "line", "title", "unit", "x": [labels], "series": [{"name", "values"}]}
    {"type": "map",  "title", "layers": [{"name", "slot"|"context", "points": [{"lat", "lon", "label", "size"?}]}]}

Every value comes from the report, the cleaned data or the trained models.
A chart that cannot be built is skipped; the text explanation never depends on it.
"""
from __future__ import annotations

import logging
from collections import Counter

import numpy as np
import pandas as pd

from app.ml.forecast import hlabel
from app.models import Report

METHOD_WORDS = {"xgboost": "model forecast", "persistence": "no change", "heuristic": "rule of thumb"}


def method_words(m: str) -> str:
    return METHOD_WORDS.get(m, m)

log = logging.getLogger(__name__)

MAX_POINTS = 600


def _r(v, n=1):
    return None if v is None or pd.isna(v) else round(float(v), n)


def bar(title, items, unit="", vertical=False, note=""):
    items = [i for i in items if i.get("value") is not None]
    return {"type": "bar", "title": title, "unit": unit, "items": items, "vertical": vertical, "note": note} if items else None


def mapchart(title, layers, note=""):
    layers = [l for l in layers if l["points"]]
    return {"type": "map", "title": title, "layers": layers, "note": note} if layers else None


def pts(df: pd.DataFrame, label, size=None, n=MAX_POINTS):
    df = df.dropna(subset=["latitude", "longitude"])
    if len(df) > n:
        df = df.sample(n, random_state=0)
    out = []
    for _, r in df.iterrows():
        p = {"lat": round(float(r["latitude"]), 5), "lon": round(float(r["longitude"]), 5),
             "label": label(r) if callable(label) else str(label)}
        if size is not None:
            p["size"] = _r(r[size] if isinstance(size, str) else size(r), 2)
        out.append(p)
    return out


def _line(k) -> str:
    try:
        return str(int(float(k))) if float(k).is_integer() else str(k)
    except (TypeError, ValueError):
        return str(k)


def coords(df: pd.DataFrame) -> bool:
    return {"latitude", "longitude"} <= set(df.columns) and df["latitude"].notna().any()


class Charts:
    def __init__(self, pipeline, ml):
        self.pipeline = pipeline
        self.ml = ml

    def build(self, topic: str, r: Report, feed: str | None, dataset_id: str) -> list[dict]:
        fn = getattr(self, "_" + topic, None)
        if not fn:
            return []
        try:
            return [c for c in fn(r, feed, dataset_id) if c]
        except Exception:  # a chart must never break the explanation
            log.exception("charts for %s / %s failed", topic, dataset_id)
            return []

    def _df(self, dataset_id):
        try:
            return self.pipeline.frame(dataset_id)
        except Exception:
            return pd.DataFrame()

    # ------------------------------------------------------------------ any dataset
    def _overview(self, r, feed, ds):
        out = []
        from app.explain.topics import TYPE_WORDS
        types = Counter(p.semantic_type for p in r.profile)
        out.append(bar("Kinds of fields", [{"label": TYPE_WORDS.get(k, k).split(" (")[0].capitalize(), "value": v}
                                           for k, v in types.most_common()], "fields"))
        df = self._df(ds)
        ts = next((p.name for p in r.profile if p.semantic_type == "timestamp"), None)
        if ts and ts in df and not r.dataset.extra.get("live_snapshot"):
            t = pd.to_datetime(df[ts], errors="coerce", utc=True).dropna()
            if t.nunique() > 1:
                span = (t.max() - t.min()).total_seconds()
                freq, fmt = ("D", "%d %b") if span > 3 * 86400 else ("h", "%d %b %H:00")
                counts = t.dt.floor(freq).value_counts().sort_index()
                out.append({"type": "line", "title": "Records over time", "unit": "records",
                            "x": [i.strftime(fmt) for i in counts.index],
                            "series": [{"name": "records", "values": [int(v) for v in counts.values]}]})
        if coords(df):
            name = next((p.name for p in r.profile if p.semantic_type in ("categorical", "text", "identifier")
                         and p.name in df), None)
            out.append(mapchart("Where the records are", [{
                "name": "records", "slot": 1,
                "points": pts(df, lambda x: str(x[name]) if name else "record")}]))
        return out

    def _fields(self, r, feed, ds):
        out = [self._missing(r)]
        df = self._df(ds)
        nums = [p for p in r.profile if p.semantic_type == "numeric" and p.name in df and p.unique > 2
                and not p.name.lower().endswith(("_id", "id"))][:4]
        for p in nums:
            v = pd.to_numeric(df[p.name], errors="coerce").dropna()
            if v.empty:
                continue
            counts, edges = np.histogram(v, bins=min(12, max(3, p.unique)))
            out.append(bar(f"How {p.label} is spread" + (f" ({p.unit})" if p.unit else ""),
                           [{"label": f"{edges[i]:.4g}–{edges[i + 1]:.4g}", "value": int(c)} for i, c in enumerate(counts)],
                           "records", vertical=True))
        cats = [p for p in r.profile if p.semantic_type == "categorical" and p.stats.get("top")][:2]
        for p in cats:
            out.append(bar(f"Most common {p.label}", [{"label": str(k), "value": int(v)}
                                                       for k, v in list(p.stats["top"].items())[:10]], "records"))
        return out

    def _quality(self, r, feed, ds):
        sev = Counter(i.severity for i in r.quality_issues)
        out = [bar("Problems by severity", [{"label": s, "value": sev.get(s, 0)} for s in ("critical", "warning", "info")],
                   "problems") if sev else None]
        hit = [i for i in r.quality_issues if i.affected_rows]
        out.append(bar("Records affected per problem", [{"label": f"{i.check} · {i.column or 'all'}", "value": i.affected_rows,
                                                         "note": i.message} for i in hit[:12]], "records"))
        out.append(self._missing(r))
        return out

    @staticmethod
    def _missing(r):
        miss = sorted((p for p in r.profile if p.missing_pct > 0), key=lambda p: -p.missing_pct)
        full = len(r.profile) - len(miss)
        return bar("Missing values per field", [{"label": p.label, "value": round(p.missing_pct, 1)} for p in miss], "% of records",
                   note=f"{full} other field{'s' if full != 1 else ''} are filled in for every record." if full else "")

    def _findings(self, r, feed, ds):
        from app.explain.topics import KIND_WORDS
        kinds = Counter(i.kind for i in r.insights)
        return [bar("Findings by type", [{"label": KIND_WORDS.get(k, k), "value": v} for k, v in kinds.most_common()],
                    "findings"),
                bar("Strongest findings", [{"label": i.title, "value": round(i.score, 2), "note": i.detail}
                                           for i in sorted(r.insights, key=lambda i: -i.score)[:10]], "score (0–1)")]

    def _anomalies(self, r, feed, ds):
        if not r.anomalies:
            return []
        out = []
        nums = {p.name: p for p in r.profile if p.semantic_type == "numeric" and p.stats.get("std")}
        items = []
        for a in r.anomalies[:15]:
            zs = [abs((a[c] - p.stats["mean"]) / p.stats["std"]) for c, p in nums.items()
                  if isinstance(a.get(c), (int, float)) and not pd.isna(a.get(c))]
            label = next((str(a[k]) for k in a if not k.startswith("_") and isinstance(a[k], str)), "record")
            if zs:
                items.append({"label": label, "value": round(max(zs), 1)})
        out.append(bar("How far each unusual record is from normal", items, "standard deviations"))
        an = pd.DataFrame(r.anomalies)
        if coords(an):
            df = self._df(ds)
            layers = []
            if coords(df):
                layers.append({"name": "all records", "slot": "context", "points": pts(df, "record")})
            label = next((c for c in an.columns if an[c].dtype == object and not c.startswith("_")), None)
            layers.append({"name": "unusual records", "slot": 8,
                           "points": pts(an, lambda x: str(x[label]) if label else "unusual")})
            out.append(mapchart("Where the unusual records are", layers))
        return out

    # ------------------------------------------------------------------ live Cluj feeds
    def _now(self, r, feed, ds):
        df = self.pipeline.frame(feed)
        if feed == "parking":
            live = df[df["free_spaces"].notna()].sort_values("occupancy_pct", ascending=False)
            return [
                bar("How full each car park is", [{"label": x["car_park"], "value": _r(x["occupancy_pct"]),
                                                   "note": f"{int(x['free_spaces'])} of {int(x['capacity'])} free"}
                                                  for _, x in live.iterrows()], "% occupied"),
                bar("Free spaces now", [{"label": x["car_park"], "value": int(x["free_spaces"])}
                                        for _, x in live.sort_values("free_spaces", ascending=False).iterrows()], "spaces"),
                mapchart("Car parks (bigger = more free spaces)", [{
                    "name": "car parks", "slot": 1,
                    "points": pts(live, lambda x: f"{x['car_park']}: {int(x['free_spaces'])} free ({x['occupancy_pct']:.0f}% full)",
                                  "free_spaces")}]),
            ]
        if feed == "bikes":
            ok = df[~df["status"].isin(["inactive", "no data"])]
            empty, full = ok[ok["bikes_available"] == 0], ok[ok["free_docks"] == 0]
            rest = ok.drop(empty.index.union(full.index))
            lab = lambda x: f"{x['station']}: {int(x['bikes_available'])} bikes, {int(x['free_docks'])} free docks"
            return [
                bar("Bikes per station (most first)", [{"label": x["station"], "value": int(x["bikes_available"])}
                                                       for _, x in ok.nlargest(15, "bikes_available").iterrows()], "bikes"),
                bar("Free docks per station (most first)", [{"label": x["station"], "value": int(x["free_docks"])}
                                                            for _, x in ok.nlargest(15, "free_docks").iterrows()], "docks"),
                mapchart("Bike stations (bigger = more bikes)", [
                    {"name": "has bikes and docks", "slot": 1, "points": pts(rest, lab, "bikes_available")},
                    {"name": "no bikes", "slot": 2, "points": pts(empty, lab)},
                    {"name": "no free docks", "slot": 3, "points": pts(full, lab)}]),
            ]
        return self._traffic_charts(df)

    def _traffic_charts(self, df):
        from app.ml import traffic
        from app.ml.geo import describe_place
        area = traffic.from_snapshot(df)
        marks = self.ml.landmarks()
        out = []
        live = df[df["in_service"] & df["status"].isin(["moving", "stopped"])]
        if "route_id" in live:
            per = live.groupby("route_id").size().nlargest(15)
            out.append(bar("Busiest lines right now", [{"label": f"line {_line(k)}",
                                                        "value": int(v)} for k, v in per.items()], "vehicles"))
        hist = self.ml.traffic_history()
        if len(hist) and hist["snapshot_at"].nunique() >= 2:
            g = hist.groupby("cell").agg(vehicles=("vehicles", "mean"), speed=("mean_speed", "mean"),
                                         latitude=("latitude", "first"), longitude=("longitude", "first"),
                                         seen=("snapshot_at", "nunique"))
            g = g[g["seen"] >= max(2, 0.3 * hist["snapshot_at"].nunique())]
            busy = g.nlargest(12, "vehicles")
            out.append(bar(f"Busiest areas on average ({hist['snapshot_at'].nunique()} snapshots)",
                           [{"label": describe_place(x["latitude"], x["longitude"], marks), "value": _r(x["vehicles"]),
                             "note": f"{x['speed']:.0f} km/h on average"} for _, x in busy.iterrows()],
                           "vehicles at once",
                           note="The feed has no street names; areas are ~1 km squares named after the nearest bike station or car park."))
        if not area.empty:
            busy = area.nlargest(12, "vehicles")
            out.append(bar("Busiest areas right now", [{"label": describe_place(x["latitude"], x["longitude"], marks),
                                                        "value": int(x["vehicles"]), "note": f"{x['mean_speed']:.0f} km/h, {int(x['routes'])} lines"}
                                                       for _, x in busy.iterrows()], "vehicles"))
            slow = area[area["vehicles"] >= 3].nsmallest(12, "mean_speed")
            out.append(bar("Slowest busy areas right now", [{"label": describe_place(x["latitude"], x["longitude"], marks),
                                                             "value": _r(x["mean_speed"]), "note": f"{int(x['vehicles'])} vehicles"}
                                                            for _, x in slow.iterrows()], "km/h"))
        lab = lambda x: f"line {x.get('route_id')}: {x.get('speed', 0):.0f} km/h ({x.get('status')})"
        out.append(mapchart("Vehicles right now", [
            {"name": "moving", "slot": 1, "points": pts(live[live["status"] == "moving"], lab)},
            {"name": "stopped", "slot": 2, "points": pts(live[live["status"] == "stopped"], lab)}]))
        return out

    def _forecast(self, r, feed, ds):
        f = self.ml.forecast(feed)
        if not f.predictions:
            return []
        hs = sorted({int(k[1:]) for p in f.predictions for k in p.forecast})
        n = len(f.predictions) if feed in ("vehicles", "si_air") else 1
        total = lambda key: sum((p.forecast.get(key, p.now) if key else p.now) or 0 for p in f.predictions) / n
        out = [{"type": "line", "title": f"{f.target[:1].upper() + f.target[1:]} — now and ahead ({'average' if n > 1 else 'total'})",
                "unit": f.unit, "x": ["now"] + [f"+{hlabel(h)}" for h in hs],
                "series": [{"name": f.target, "values": [round(total(None), 1)] + [round(total(f"+{h}"), 1) for h in hs]}]}]
        last = f"+{hs[-1]}"
        delta = sorted(f.predictions, key=lambda p: p.forecast.get(last, 0) - (p.now or 0))
        moves = delta[:8] + [p for p in delta[::-1][:8] if p not in delta[:8]]
        if all(abs(p.forecast.get(last, 0) - (p.now or 0)) < 1e-9 for p in moves):
            out[0]["note"] = ("The forecast stays flat: no trained model is in use for this feed "
                              "(“How the forecasts work” below says why).")
            moves = []
        out.append(bar(f"Expected change in the next {hlabel(hs[-1])}", [
            {"label": p.name, "value": round(p.forecast.get(last, 0) - (p.now or 0), 1),
             "note": f"{p.now or 0:.0f} → {p.forecast.get(last, 0):.0f}"} for p in moves], f.unit))
        df = pd.DataFrame([{"latitude": p.latitude, "longitude": p.longitude, "name": p.name, "now": p.now,
                            "later": p.forecast.get(last), "flag": p.flag} for p in f.predictions
                           if p.now is not None and p.forecast.get(last) is not None])
        if coords(df):
            df["d"] = df["later"] - df["now"]
            lab = lambda x: f"{x['name']}: {x['now']:.0f} → {x['later']:.0f} {f.unit}" + (f" ({x['flag']})" if x["flag"] else "")
            out.append(mapchart(f"Where it goes up or down in {hlabel(hs[-1])}", [
                {"name": "going up", "slot": 1, "points": pts(df[df["d"] > 0], lab, lambda x: abs(x["d"]))},
                {"name": "going down", "slot": 2, "points": pts(df[df["d"] < 0], lab, lambda x: abs(x["d"]))},
                {"name": "no change", "slot": "context", "points": pts(df[df["d"] == 0], lab)}]))
        return out

    def _planning(self, r, feed, ds):
        p = self.ml.plan()
        names = {"new_bike_station": "new bike station", "bus_or_bike_lane": "bus or bike lane",
                 "transit_gap": "new stop / route extension", "mobility_hub": "mobility hub (car park often full)",
                 "rebalance": "bike station to refill or empty"}
        m = p.map
        ctx = []
        if m.get("stations"):
            ctx.append({"name": "existing bike stations", "slot": "context",
                        "points": pts(pd.DataFrame(m["stations"]), lambda x: f"bike station {x['station']}")})
        if m.get("car_parks"):
            ctx.append({"name": "existing car parks", "slot": "context",
                        "points": pts(pd.DataFrame(m["car_parks"]), lambda x: f"car park {x['car_park']}")})
        recs = pd.DataFrame([{"kind": x.kind, "latitude": x.latitude, "longitude": x.longitude, "title": x.title,
                              "score": x.score} for x in p.recommendations])
        layers = []
        if len(recs):
            for slot, kind in enumerate(("new_bike_station", "bus_or_bike_lane", "transit_gap", "mobility_hub", "rebalance"), 1):
                sub = recs[recs["kind"] == kind]
                layers.append({"name": names[kind], "slot": slot,
                               "points": pts(sub, lambda x: x["title"], lambda x: 0.4 + x["score"])})
        out = [mapchart("Where to build or change what", ctx + layers,
                        note="Toggle layers in the map's top-right corner. Grey dots are what exists today.")]
        if m.get("traffic"):
            t = pd.DataFrame(m["traffic"]).dropna(subset=["mean_speed"])
            t = t[t["vehicles"] >= 2]
            out.append(mapchart("Public transport speed by area (bigger = more vehicles)", [
                {"name": "slow (under 10 km/h)", "slot": 8, "points": pts(t[t["mean_speed"] < 10],
                                                                          lambda x: f"{x['mean_speed']:.0f} km/h, {int(x['vehicles'])} vehicles", "vehicles")},
                {"name": "10 km/h or faster", "slot": 1, "points": pts(t[t["mean_speed"] >= 10],
                                                                        lambda x: f"{x['mean_speed']:.0f} km/h, {int(x['vehicles'])} vehicles", "vehicles")}]))
        kinds = Counter(x.kind for x in p.recommendations)
        out.append(bar("Suggestions by type", [{"label": names.get(k, k), "value": v} for k, v in kinds.most_common()],
                       "suggestions"))
        top = sorted(p.recommendations, key=lambda x: -x.score)[:12]
        out.append(bar("Strongest suggestions", [{"label": x.title, "value": round(x.score, 2), "note": names.get(x.kind, x.kind)}
                                                 for x in top], "score"))
        return out

    def _models(self, r, feed, ds):
        f = self.ml.forecast(feed)
        out = []
        cards = [m for m in f.models if m.mae is not None]
        if cards:
            items = []
            for m in cards:
                items.append({"label": f"+{hlabel(m.horizon_min)} · model", "value": _r(m.mae, 2), "note": method_words(m.method)})
                if m.baseline_mae is not None:
                    items.append({"label": f"+{hlabel(m.horizon_min)} · no change", "value": _r(m.baseline_mae, 2)})
            out.append(bar(f"Typical error, lower is better ({f.target})", items, f.unit))
            out.append(bar("How much better than assuming no change", [
                {"label": f"+{hlabel(m.horizon_min)}", "value": round(100 * (m.skill or 0), 0)} for m in cards], "%"))
        feats = next((m.top_features for m in f.models if m.top_features), [])
        if feats:
            out.append(bar("What the model looks at most (most important first)",
                           [{"label": x, "value": len(feats) - i} for i, x in enumerate(feats)], "rank"))
        return out
