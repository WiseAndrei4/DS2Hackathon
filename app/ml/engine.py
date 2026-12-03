"""Runs the forecasting and planning models on the live feeds and their history.

Fitting is a separate, explicit step: `python scripts/train.py` (or
POST /api/ml/train) calls train_forecast / train_site, which save the models
to MODEL_DIR. The server only loads them and predicts from each new snapshot.
Until a model exists, forecasts assume "no change" and new bike stations are
ranked by a transparent heuristic. With ML_AUTO_TRAIN=true the server also
retrains on its own (at most every RETRAIN_MIN minutes).
Everything is computed in this container; no external AI service.
"""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd

from app.analysis.insights import fmt
from app.config import Settings
from app.connector.edc_client import ConnectorError
from app.ml import forecast as fc
from app.ml import planning, traffic
from app.ml.geo import describe_place, osm_link
from app.ml.store import FORECAST, SITES, ModelStore
from app.models import Forecast, Insight, ModelCard, Plan, Prediction, Recommendation

log = logging.getLogger(__name__)
RETRAIN_MIN = 30
NO_MODEL = "no trained model yet: run `python scripts/train.py`"
FEEDS = ("bikes", "parking", "vehicles")

SPECS = {
    "bikes": fc.Spec(feed="bikes", entity="station_id", y="bikes_available", label="bikes available",
                     unit="bikes", cap="usable_docks", exog=["docks_out_of_service"]),
    "parking": fc.Spec(feed="parking", entity="car_park", y="free_spaces", label="free spaces", unit="spaces",
                       cap="capacity", exog=["entries_5min", "exits_5min", "entries_15min", "exits_15min",
                                             "net_inflow_15min"]),
    "vehicles": fc.Spec(feed="vehicles", entity="cell", y="mean_speed", label="average public transport speed",
                        unit="km/h", hi=80, exog=["vehicles", "moving", "routes"]),
}
FEATURE_WORDS = {
    "now": "the value now", "hour_sin": "time of day", "hour_cos": "time of day", "dow_sin": "day of week",
    "dow_cos": "day of week", "weekend": "weekend", "series": "which station / car park / area",
    "capacity": "capacity", "share_of_capacity": "how full it is", "km_from_centre": "distance from the centre",
    "net_inflow_15min": "cars in minus out (15 min)", "vehicles": "vehicles in the area", "routes": "routes in the area",
    "moving": "vehicles moving", "transit_vehicles": "public transport nearby", "transit_routes": "routes nearby",
    "transit_speed": "bus speed nearby", "parking_pressure": "car park occupancy nearby",
    "parking_capacity_near": "car park spaces nearby", "bike_stations_800m": "bike stations within 800 m",
    "dist_bike_m": "distance to the nearest bike station",
}


def words(features: list[str]) -> list[str]:
    out = []
    for f in features:
        w = FEATURE_WORDS.get(f) or (f"how it changed in the last {f.split('_')[2]}" if f.startswith("change_last")
                                     else f.replace("_", " "))
        if w not in out:
            out.append(w)
    return out


class MobilityML:
    def __init__(self, settings: Settings, source, pipeline):
        self.s = settings
        self.source = source
        self.pipeline = pipeline
        self.store = ModelStore(settings.model_dir)
        self._auto: dict[str, tuple[float, int]] = {}  # ML_AUTO_TRAIN: feed -> (trained_at, snapshots)
        self._forecasts: dict[str, tuple[int, float, Forecast]] = {}  # feed -> (snapshots, made_at, result)
        self._plan: tuple[float, Plan] | None = None
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ availability

    @property
    def feeds(self) -> list[str]:
        return [k for k in FEEDS if k in getattr(self.source, "feeds", {})]

    def available(self, feed: str) -> bool:
        return feed in self.feeds

    def _frame(self, dataset_id: str) -> pd.DataFrame | None:
        try:
            return self.pipeline.frame(dataset_id)
        except (ConnectorError, KeyError) as e:
            log.warning("ML: %s unavailable: %s", dataset_id, e)
            return None

    # ------------------------------------------------------------------ panels

    def traffic_history(self) -> pd.DataFrame:
        rows = []
        for snap in self.source.history("vehicles"):
            data = snap.get("data")
            if isinstance(data, list):
                rows.extend({"snapshot_at": snap["t"], **r} for r in data if isinstance(r, dict) and "cell" in r)
        if not rows:
            return pd.DataFrame(columns=["snapshot_at", "cell", "latitude", "longitude", "vehicles", "moving",
                                         "mean_speed", "moving_speed", "routes"])
        df = pd.DataFrame(rows)
        df["snapshot_at"] = pd.to_datetime(df["snapshot_at"], utc=True)
        for c in ("vehicles", "moving", "mean_speed", "moving_speed", "routes", "latitude", "longitude"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        return df

    def panel(self, feed: str) -> pd.DataFrame | None:
        if feed == "vehicles":
            df = self.traffic_history()
            if df.empty:
                return None
            n = df["snapshot_at"].nunique()
            seen = df.groupby("cell")["snapshot_at"].nunique()
            return df[df["cell"].isin(seen[seen >= max(1, 0.3 * n)].index)].reset_index(drop=True)
        df = self._frame(feed + "@history")
        if df is None or df.empty:
            return None
        if feed == "bikes":
            df = df[~df["status"].isin(["inactive", "no data"])].copy()
            df["usable_docks"] = df["bikes_available"] + df["free_docks"]
            df["station_id"] = df["station_id"].astype("Int64").astype(str)
        else:
            df = df[df["free_spaces"].notna()].copy()
        return df

    def _names(self, feed: str, panel: pd.DataFrame) -> dict[str, tuple[str, float, float]]:
        last = panel[panel["snapshot_at"] == panel["snapshot_at"].max()]
        ent = SPECS[feed].entity
        if feed == "vehicles":
            marks = self.landmarks()
            return {str(r[ent]): ("Area " + describe_place(r["latitude"], r["longitude"], marks),
                                  r["latitude"], r["longitude"]) for _, r in last.iterrows()}
        name = "station" if feed == "bikes" else "car_park"
        return {str(r[ent]): (str(r[name]), r["latitude"], r["longitude"]) for _, r in last.iterrows()}

    def landmarks(self) -> list[tuple[str, float, float]]:
        out = []
        for ds, col in (("bikes", "station"), ("parking", "car_park")):
            if self.available(ds):
                df = self._frame(ds)
                if df is not None and col in df:
                    out += [(str(r[col]), float(r["latitude"]), float(r["longitude"]))
                            for _, r in df.dropna(subset=["latitude", "longitude"]).iterrows()]
        return out

    # ------------------------------------------------------------------ forecasts

    def forecast(self, feed: str) -> Forecast:
        if not self.available(feed):
            raise KeyError(feed)
        spec = SPECS[feed]
        with self._lock:
            snaps = len(self.source.history(feed))
            hit = self._forecasts.get(feed)
            if hit and hit[0] == snaps and time.time() - hit[1] < self.s.live_ttl_s:
                return hit[2]
            panel = self.panel(feed)
            if panel is None or panel.empty:
                res = Forecast(feed=feed, target=spec.label, unit=spec.unit, history_snapshots=snaps,
                               insights=[self._collecting(feed, snaps, 0.0)])
                self._forecasts[feed] = (snaps, time.time(), res)
                return res
            models, cats, trained_at = self._models_for(feed, panel, snaps)
            pred = fc.predict(panel, spec, models, cats)
            res = self._result(feed, spec, panel, models, pred, snaps, trained_at)
            self._forecasts[feed] = (snaps, time.time(), res)
            return res

    def _models_for(self, feed: str, panel: pd.DataFrame, snaps: int):
        """(models per horizon, series categories, trained_at) from MODEL_DIR; never fits
        unless ML_AUTO_TRAIN is on."""
        if self.s.ml_auto_train:
            last = self._auto.get(feed)
            saved = self.store.load(FORECAST.format(feed=feed))
            stale = not saved or not last or time.time() - last[0] > RETRAIN_MIN * 60 or (
                not any(m.model is not None for m in saved["models"].values()) and snaps != last[1])
            if stale:
                self.train_forecast(feed, panel)
        saved = self.store.load(FORECAST.format(feed=feed))
        if saved:
            return saved["models"], saved["cats"], saved.get("saved_at")
        return fc.untrained(NO_MODEL), [], None

    # ------------------------------------------------------------------ training (explicit)

    def train_forecast(self, feed: str, panel: pd.DataFrame | None = None) -> dict:
        """Fit the 15/30/60 min models of one feed on its recorded history and save them."""
        if not self.available(feed):
            raise KeyError(feed)
        panel = self.panel(feed) if panel is None else panel
        if panel is None or panel.empty:
            raise ValueError(f"no recorded {feed} history yet; record snapshots first (scripts/collect.py)")
        snaps = len(self.source.history(feed))
        t0 = time.time()
        models, cats = fc.train_all(panel, SPECS[feed], self.s.ml_use_model, self.s.ml_min_rows)
        log.info("trained %s forecasts on %s rows in %.1fs", feed, len(panel), time.time() - t0)
        self.store.save(FORECAST.format(feed=feed), {
            "feed": feed, "models": models, "cats": cats, "rows": len(panel), "history_snapshots": snaps,
            "history_from": panel["snapshot_at"].min().isoformat(), "history_to": panel["snapshot_at"].max().isoformat()})
        with self._lock:
            self._auto[feed] = (time.time(), snaps)
            self._forecasts.pop(feed, None)
            self._plan = None
        return models

    def train_site(self) -> planning.SiteModel:
        """Fit the bike-station demand model on the recorded history and save it."""
        if not self.available("bikes"):
            raise KeyError("bikes")
        inp = self._site_inputs(live=False)
        if inp.stations.empty:
            raise ValueError("no recorded bike history yet; record snapshots first (scripts/collect.py)")
        model, card = planning.train_site_model(inp.stations, inp.area, inp.parks, inp.turnover, inp.hours)
        self.store.save(SITES, {"model": model, "card": card})
        with self._lock:
            self._auto["sites"] = (time.time(), 0)
            self._plan = None
        return card

    def _site_model(self, inp):
        if self.s.ml_auto_train and self.available("bikes"):
            last = self._auto.get("sites")
            if not last or time.time() - last[0] > RETRAIN_MIN * 60:
                try:
                    self.train_site()
                except Exception:
                    log.exception("site model training failed")
        saved = self.store.load(SITES)
        if saved:
            return saved["model"], saved["card"], saved.get("saved_at")
        return None, planning.SiteModel(
            method="heuristic", note=NO_MODEL + "; places are ranked by a transparent heuristic meanwhile"), None

    # ------------------------------------------------------------------ results

    def _result(self, feed, spec, panel, models, pred, snaps, trained_at=None) -> Forecast:
        hours = (panel["snapshot_at"].max() - panel["snapshot_at"].min()).total_seconds() / 3600
        names = self._names(feed, panel)
        cards = [ModelCard(
            name=f"{spec.label.capitalize()} in {h} min", method=m.method, horizon_min=h,
            train_rows=m.train_rows, test_rows=m.test_rows, unit=spec.unit,
            mae=_r(m.mae), baseline_mae=_r(m.baseline_mae), skill=_r(m.skill),
            top_features=words(m.top_features), note=m.note, trained_at=trained_at) for h, m in models.items()]
        last = panel[panel["snapshot_at"] == panel["snapshot_at"].max()]
        caps = last.set_index(last[spec.entity].astype(str))[spec.cap] if spec.cap else None
        preds = []
        for _, r in pred.iterrows():
            name, lat, lon = names.get(r["entity"], (r["entity"], None, None))
            cap = float(caps.get(r["entity"])) if caps is not None and pd.notna(caps.get(r["entity"])) else None
            f = {f"+{h}": round(float(r[f"+{h}"]), 1) for h in models}
            preds.append(Prediction(id=r["entity"], name=name, latitude=_r(lat, 6), longitude=_r(lon, 6),
                                    now=_r(r["now"]), capacity=cap, forecast=f,
                                    flag=_flag(feed, r["now"], f, cap)))
        res = Forecast(feed=feed, target=spec.label, unit=spec.unit, at=pred["at"].iloc[0].isoformat() if len(pred) else None,
                       history_snapshots=snaps, history_hours=round(hours, 1), models=cards, predictions=preds)
        res.insights = self._insights(feed, res)
        return res

    def _collecting(self, feed: str, snaps: int, hours: float, trained: bool = False) -> Insight:
        step = max(self.s.poll_interval_s, 60) / 60
        if trained:
            title = f"Forecast model is trained but not used yet ({snaps} snapshots, {hours:.1f} h recorded)"
            how = "Retrain it with `python scripts/train.py` as more history is recorded"
        elif self.s.ml_auto_train:
            title = f"Forecast model is still learning ({snaps} snapshots, {hours:.1f} h)"
            how = "The XGBoost forecast trains itself once a few hours of snapshots exist"
        else:
            title = f"No trained forecast model yet ({snaps} snapshots, {hours:.1f} h recorded)"
            how = "Train the XGBoost forecast with `python scripts/train.py` once a few hours of snapshots exist"
        return Insight(kind="forecast", score=0.75, columns=[], title=title,
                       detail=f"{how} (one snapshot every {step:g} min); it learns daily patterns after a few days. "
                              "Until then forecasts assume no change.")

    def _insights(self, feed: str, res: Forecast) -> list[Insight]:
        out = []
        card = next((c for c in res.models if c.horizon_min == 30), None)
        if not card or card.method != "xgboost":
            out.append(self._collecting(feed, res.history_snapshots, res.history_hours,
                                        trained=bool(card and card.trained_at)))
            if card and card.note and card.baseline_mae is not None:
                out[-1].detail += f" Last check: {card.note}."
        else:
            drivers = f" Driven mostly by {', '.join(card.top_features[:3])}." if card.top_features else ""
            if card.skill is None:
                title = "XGBoost forecast in use (error not measured yet)"
                detail = (f"Trained on {card.train_rows} examples from {res.history_hours} h of history, too little "
                          "to also keep a test period." + drivers)
            else:
                better = card.skill >= fc.MIN_SKILL
                title = (f"XGBoost forecast: {card.skill * 100:.0f}% more accurate than 'no change' at 30 min" if better
                         else "XGBoost forecast in use; on this short history it is not yet better than 'no change'")
                detail = (f"Typical error {fmt(card.mae)} {res.unit} (vs {fmt(card.baseline_mae)} assuming no change), "
                          f"checked on the most recent {card.test_rows} cases it had not seen." + drivers)
            out.append(Insight(kind="forecast", score=0.8, columns=[], title=title, detail=detail))
        flagged = [p for p in res.predictions if p.flag]
        by_flag: dict[str, list[Prediction]] = {}
        for p in flagged:
            by_flag.setdefault(p.flag, []).append(p)
        for flag, ps in by_flag.items():
            out.append(Insight(kind="forecast", score=0.92, columns=[],
                               title=f"{len(ps)} {_noun(feed, len(ps))} {flag}",
                               detail=", ".join(f"{p.name} ({fmt(p.now)} → {fmt(p.forecast.get('+60', p.now))} {res.unit})"
                                                for p in ps[:6]) + "."))
        if feed == "vehicles" and res.predictions:
            now = np.mean([p.now for p in res.predictions if p.now is not None])
            later = np.mean([p.forecast["+60"] for p in res.predictions if "+60" in p.forecast])
            out.append(Insight(kind="forecast", score=0.85, columns=[],
                               title=f"Public transport speed in the next hour: {fmt(now)} → {fmt(later)} km/h",
                               detail=f"Average over {len(res.predictions)} areas the buses, trolleybuses and trams "
                                      "serve. Lower speed means more congestion."))
        return out

    # ------------------------------------------------------------------ planning

    def plan(self) -> Plan:
        with self._lock:
            if self._plan and time.time() - self._plan[0] < max(self.s.live_ttl_s, 120):
                return self._plan[1]
            p = self._make_plan()
            self._plan = (time.time(), p)
            return p

    def _site_inputs(self, live: bool = True) -> SimpleNamespace:
        """What every planning model sees. live=False (training) uses only recorded history."""
        notes = []
        traffic_hist = self.traffic_history() if self.available("vehicles") else pd.DataFrame()
        if traffic_hist["snapshot_at"].nunique() >= 3 if len(traffic_hist) else False:
            area = traffic_hist.groupby("cell").agg(latitude=("latitude", "first"), longitude=("longitude", "first"),
                                                    vehicles=("vehicles", "mean"), routes=("routes", "max"),
                                                    mean_speed=("mean_speed", "mean")).reset_index()
            notes.append(f"Public transport activity: average of {traffic_hist['snapshot_at'].nunique()} recorded snapshots.")
        else:
            veh = self._frame("vehicles") if live and self.available("vehicles") else None
            area = traffic.from_snapshot(veh) if veh is not None else pd.DataFrame()
            if len(area):
                notes.append("Public transport activity: the current snapshot only (history is still being recorded).")

        bikes_hist = self._frame("bikes@history") if self.available("bikes") else None
        if live:
            bikes_now = self._frame("bikes") if self.available("bikes") else None
        elif bikes_hist is not None and len(bikes_hist):
            bikes_now = bikes_hist[bikes_hist["snapshot_at"] == bikes_hist["snapshot_at"].max()]
        else:
            bikes_now = None
        stations = (bikes_now[~bikes_now["status"].isin(["inactive", "no data"])]
                    if bikes_now is not None else pd.DataFrame(columns=["station_id", "station", "latitude", "longitude"]))

        park_hist = self._frame("parking@history") if self.available("parking") else None
        parks = pd.DataFrame(columns=["car_park", "latitude", "longitude", "capacity", "occupancy_pct"])
        busy = pd.DataFrame()
        if park_hist is not None and len(park_hist):
            busy = planning.busy_car_parks(park_hist)
            parks = busy.rename(columns={"mean_occupancy": "occupancy_pct"})
        turnover, hours = (planning.station_turnover(bikes_hist) if bikes_hist is not None and len(bikes_hist)
                           else (pd.Series(dtype=float), 0.0))
        return SimpleNamespace(notes=notes, traffic_hist=traffic_hist, area=area, stations=stations, parks=parks,
                               busy=busy, turnover=turnover, hours=hours)

    def _make_plan(self) -> Plan:
        recs = []
        marks = self.landmarks()
        inp = self._site_inputs()
        notes, traffic_hist, area, stations = inp.notes, inp.traffic_hist, inp.area, inp.stations
        parks, busy, turnover = inp.parks, inp.busy, inp.turnover

        # 1. new bike stations
        card = None
        if len(stations):
            model, sm, trained_at = self._site_model(inp)
            picks = planning.rank_new_stations(stations, area, parks, model)
            card = ModelCard(name="Bike station demand (site suitability)", method=sm.method,
                             train_rows=sm.stations, unit="bikes/hour", cv_rank_corr=sm.cv_rank_corr,
                             top_features=words(sm.top_features), note=sm.note, trained_at=trained_at)
            busiest = float(turnover.quantile(0.67)) if len(turnover) else None
            for _, r in picks.iterrows():
                lat, lon = float(r["latitude"]), float(r["longitude"])
                why = [f"nearest bike station {int(r['dist_bike_m'])} m away",
                       f"~{r['transit_vehicles']:.0f} public transport vehicles nearby on {int(r['transit_routes'])} routes"
                       if pd.notna(r["transit_vehicles"]) else None,
                       f"car parks nearby {r['parking_pressure']:.0f}% full on average" if r["parking_capacity_near"] >= 50 else None]
                use = ""
                if pd.notna(r.get("predicted_use")):
                    use = f" The model expects about {r['predicted_use']:.1f} bike movements per hour" + (
                        ", like the busiest third of current stations." if busiest and r["predicted_use"] >= busiest else ".")
                recs.append(Recommendation(
                    kind="new_bike_station", score=round(float(r["score"]), 3), latitude=round(lat, 5), longitude=round(lon, 5),
                    map_url=osm_link(lat, lon),
                    title=f"New bike station {describe_place(lat, lon, marks)}",
                    detail="; ".join(w for w in why if w).capitalize() + "." + use,
                    evidence={k: _r(r[k]) for k in planning.SITE_FEATURES if k in r}))

        # 2. bus priority / bike lanes
        if len(traffic_hist) and traffic_hist["snapshot_at"].nunique() >= 3:
            for _, r in planning.slow_corridors(traffic_hist).iterrows():
                lat, lon = float(r["latitude"]), float(r["longitude"])
                recs.append(Recommendation(
                    kind="bus_or_bike_lane", score=round(float(min(1.0, r["slowness"])), 3),
                    latitude=round(lat, 5), longitude=round(lon, 5), map_url=osm_link(lat, lon),
                    title=f"Bus priority or protected bike lane {describe_place(lat, lon, marks)}",
                    detail=f"About {r['vehicles']:.0f} vehicles on {int(r['routes'])} routes are in this ~1 km area at any "
                           f"time and average {r['mean_speed']:.0f} km/h, {100 * r['slowness']:.0f}% slower than the "
                           f"city-wide {r['city_speed']:.0f} km/h. A dedicated lane would speed up every route here, "
                           "and bikes would beat the buses through it.",
                    evidence={"vehicles": _r(r["vehicles"]), "routes": int(r["routes"]),
                              "mean_speed": _r(r["mean_speed"]), "city_speed": _r(r["city_speed"])}))
        elif self.available("vehicles"):
            notes.append("Lane corridors need at least 3 recorded traffic snapshots; none suggested yet.")

        # 3. mobility hubs at car parks that fill up
        for _, r in busy.iterrows() if len(busy) else []:
            if r["full_share"] < 0.3:
                continue
            lat, lon = float(r["latitude"]), float(r["longitude"])
            d_bike = float(planning.dist_m(lat, lon, stations["latitude"], stations["longitude"]).min()) if len(stations) else None
            routes = 0
            if len(area):
                near = planning.dist_m(lat, lon, area["latitude"], area["longitude"]) < 1000
                routes = int(area.loc[near, "routes"].max()) if near.any() else 0
            hub = (f"No bike station within {int(d_bike)} m: add one here" if d_bike and d_bike > planning.WALK_M
                   else "A bike station is close: sign it as an alternative")
            recs.append(Recommendation(
                kind="mobility_hub", score=round(float(r["full_share"]), 3), latitude=round(lat, 5),
                longitude=round(lon, 5), map_url=osm_link(lat, lon),
                title=f"Mobility hub at {r['car_park']}",
                detail=f"Full in {100 * r['full_share']:.0f}% of the recorded snapshots ({int(r['capacity'])} spaces). "
                       f"{hub}; up to {routes} public transport routes pass within 1 km. Pointing drivers to "
                       "park & ride or a bike takes pressure off this car park.",
                evidence={"full_share": _r(r["full_share"]), "dist_bike_m": _r(d_bike), "routes_1km": routes}))

        # 4. public transport gaps: measured demand, few buses/trams nearby
        if len(area):
            for _, r in planning.transit_gaps(stations, turnover, area, parks).iterrows():
                lat, lon = float(r["latitude"]), float(r["longitude"])
                use = (f"{r['demand']:.1f} bike movements per hour" if r["kind"] == "bike station"
                       else f"{r['demand']:.0f}% full on average")
                recs.append(Recommendation(
                    kind="transit_gap", score=round(float(r["score"]), 3), latitude=round(lat, 5),
                    longitude=round(lon, 5), map_url=osm_link(lat, lon),
                    title=f"New public transport stop or route extension near {r['name']}",
                    detail=f"This {r['kind']} is busier than {100 * r['demand_pct']:.0f}% of the {r['kind']}s ({use}), "
                           f"but only ~{r['transit_vehicles']:.1f} buses, trolleybuses or trams are nearby at a time, on "
                           f"{int(r['transit_routes'])} routes (less than {100 * r['supply_pct']:.0f}% of the places "
                           "measured). People already travel here; public transport barely serves it.",
                    evidence={"demand": _r(r["demand"]), "demand_pct": _r(r["demand_pct"]),
                              "transit_vehicles": _r(r["transit_vehicles"]), "transit_routes": int(r["transit_routes"]),
                              "supply_pct": _r(r["supply_pct"])}))

        # 5. rebalancing from the bike forecast
        if self.available("bikes"):
            try:
                f = self.forecast("bikes")
                for p in [p for p in f.predictions if p.flag][:6]:
                    recs.append(Recommendation(
                        kind="rebalance", score=0.5, latitude=p.latitude, longitude=p.longitude,
                        map_url=osm_link(p.latitude, p.longitude) if p.latitude else None,
                        title=f"Rebalance {p.name}: {p.flag}",
                        detail=f"{fmt(p.now)} bikes now, {fmt(p.forecast.get('+60'))} expected in an hour "
                               f"({'XGBoost' if any(m.method == 'xgboost' for m in f.models) else 'no-change'} forecast)."))
            except Exception:
                log.exception("bike forecast for rebalancing failed")

        return Plan(generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), site_model=card,
                    recommendations=recs, notes=notes, map=self._map(stations, parks, area, recs))

    @staticmethod
    def _map(stations, parks, area, recs) -> dict:
        def rows(df, cols):
            return [{c: _r(v, 6) if isinstance(v, float) else v for c, v in r.items()}
                    for r in df[[c for c in cols if c in df]].dropna(subset=["latitude", "longitude"]).to_dict("records")] \
                if len(df) else []
        return {"stations": rows(stations, ["station", "latitude", "longitude", "bikes_available", "fill_pct"]),
                "car_parks": rows(parks, ["car_park", "latitude", "longitude", "occupancy_pct", "capacity"]),
                "traffic": rows(area, ["latitude", "longitude", "vehicles", "mean_speed", "routes"]),
                "recommendations": [{"kind": r.kind, "title": r.title, "latitude": r.latitude, "longitude": r.longitude}
                                    for r in recs if r.latitude is not None]}

    # ------------------------------------------------------------------ report hook

    def insights_for(self, dataset_id: str) -> list[Insight]:
        feed = dataset_id.removesuffix("@history")
        if not self.available(feed):
            return []
        try:
            return self.forecast(feed).insights
        except Exception:
            log.exception("forecast for %s failed", feed)
            return []

    def status(self) -> dict:
        out = {"model_dir": str(self.store.dir), "auto_train": self.s.ml_auto_train}
        for feed in self.feeds:
            saved = self.store.load(FORECAST.format(feed=feed))
            out[feed] = {
                "snapshots": len(self.source.history(feed)),
                "trained_at": saved.get("saved_at") if saved else None,
                "trained_on_snapshots": saved.get("history_snapshots") if saved else None,
                "horizons": {h: m.method for h, m in saved["models"].items()} if saved else {},
            }
        sites = self.store.load(SITES)
        out["bike_sites"] = {"trained_at": sites.get("saved_at"), "method": sites["card"].method,
                             "note": sites["card"].note} if sites else None
        return out


def _r(v, nd: int = 2):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    return None if np.isnan(f) else round(f, nd)


def _noun(feed: str, n: int) -> str:
    return {"bikes": "station" if n == 1 else "stations", "parking": "car park" if n == 1 else "car parks",
            "vehicles": "area" if n == 1 else "areas"}[feed]


def _flag(feed: str, now, f: dict[str, float], cap: float | None) -> str | None:
    if now is None or (isinstance(now, float) and np.isnan(now)) or not f:
        return None
    later = f.get("+60", f[max(f)])
    soon = min(f.values()) if feed != "vehicles" else None
    if feed == "bikes":
        if now <= 1:
            return None  # already shown as empty by the live analysis
        if soon is not None and soon <= 1:
            return "may run out of bikes within the hour"
        if cap and now < cap - 1 and max(f.values()) >= cap - 1:
            return "may have no free dock within the hour"
    elif feed == "parking" and cap:
        if now > 0.03 * cap and soon is not None and soon <= max(2, 0.03 * cap):
            return "may be full within the hour"
    elif feed == "vehicles" and now >= 8:
        if later <= 0.75 * now:
            return "expected to slow down in the next hour"
    return None
