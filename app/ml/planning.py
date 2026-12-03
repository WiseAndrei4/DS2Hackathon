"""Where should new mobility infrastructure go? Built only from the three feeds.

1. New bike-sharing stations (site-suitability model).
   Every place gets the same description of its surroundings: public transport
   activity (vehicles, routes, speed nearby), car park pressure, how many bike
   stations are close, distance to the centre. An XGBoost regressor learns, on
   the existing stations, which surroundings go with heavy bike use (turnover:
   bikes taken + returned per hour, measured from the recorded history). It
   then scores places with no station within walking distance. Cross-validated
   on the stations, so the card shows whether the model ranks them better than
   chance. Until there is an hour of history, a transparent heuristic ranks the
   places instead, and the card says so.

2. Bus priority / protected bike lane corridors: areas where many vehicles on
   many routes crawl, persistently (from the recorded traffic history).

3. Mobility hubs: car parks that are often full, with what is (not) nearby
   to give drivers an alternative.

4. Public transport gaps: busy bike stations and car parks that fill up,
   with few buses/trams/routes nearby (candidates for a new stop or a route
   extension).

5. Bike rebalancing: stations the forecast says will run empty or full.

The site model is fitted only by scripts/train.py (or ML_AUTO_TRAIN=true);
train_site_model fits it, rank_new_stations only uses it.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from app.ml.geo import CENTER, M_PER_DEG_LAT, M_PER_DEG_LON, dist_m, pairwise_m

log = logging.getLogger(__name__)

WALK_M = 300            # a station closer than this already serves a place
GAP_FULL_M = 800        # beyond this a place counts as fully unserved
CANDIDATE_M = 400       # candidate grid spacing
MIN_SEPARATION_M = 700  # between two recommended stations
MIN_HISTORY_H = 1.0     # history needed to measure station turnover
SITE_FEATURES = ["transit_vehicles", "transit_routes", "transit_speed", "parking_pressure",
                 "parking_capacity_near", "bike_stations_800m", "dist_bike_m", "km_from_centre"]


@dataclass
class SiteModel:
    method: str                          # "xgboost" | "heuristic"
    stations: int = 0
    history_hours: float = 0.0
    cv_r2: float | None = None
    cv_rank_corr: float | None = None    # Spearman between predicted and measured use
    top_features: list[str] = field(default_factory=list)
    note: str = ""


# --------------------------------------------------------------------------- features

def _kernel(d: np.ndarray, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * (d / sigma) ** 2)


def describe_sites(lat, lon, traffic: pd.DataFrame, parks: pd.DataFrame, stations: pd.DataFrame,
                   exclude_self: bool = False) -> pd.DataFrame:
    """Surroundings of each (lat, lon). `traffic`: per-area means; `parks`: car parks with
    occupancy; `stations`: active bike stations. exclude_self: the sites are the stations."""
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    X = pd.DataFrame(index=range(len(lat)))
    if len(traffic):
        w = _kernel(pairwise_m(lat, lon, traffic["latitude"], traffic["longitude"]), 600)
        X["transit_vehicles"] = w @ traffic["vehicles"].to_numpy(dtype=float)
        X["transit_routes"] = (w * traffic["routes"].to_numpy(dtype=float)).max(axis=1)
        spd = traffic["mean_speed"].to_numpy(dtype=float)
        ws = w * ~np.isnan(spd)
        X["transit_speed"] = np.where(ws.sum(1) > 0.05, (ws * np.nan_to_num(spd)).sum(1) / np.maximum(ws.sum(1), 1e-9), np.nan)
    else:
        X["transit_vehicles"] = X["transit_routes"] = X["transit_speed"] = np.nan
    if len(parks):
        w = _kernel(pairwise_m(lat, lon, parks["latitude"], parks["longitude"]), 700)
        occ = parks["occupancy_pct"].to_numpy(dtype=float)
        cap = parks["capacity"].to_numpy(dtype=float)
        wv = w * ~np.isnan(occ)
        X["parking_pressure"] = np.where(wv.sum(1) > 0.05, (wv * np.nan_to_num(occ)).sum(1) / np.maximum(wv.sum(1), 1e-9), 0.0)
        X["parking_capacity_near"] = w @ np.nan_to_num(cap)
    else:
        X["parking_pressure"] = X["parking_capacity_near"] = 0.0
    if len(stations):
        d = pairwise_m(lat, lon, stations["latitude"], stations["longitude"])
        if exclude_self:
            d[d < 1] = np.inf
        X["bike_stations_800m"] = (d < 800).sum(axis=1)
        X["dist_bike_m"] = d.min(axis=1)
    else:
        X["bike_stations_800m"], X["dist_bike_m"] = 0, 5000.0
    X["km_from_centre"] = dist_m(lat, lon, *CENTER) / 1000
    return X[SITE_FEATURES]


def station_turnover(bikes_hist: pd.DataFrame) -> tuple[pd.Series, float]:
    """Bikes taken + returned per hour at each station (a lower bound: two trips
    between snapshots can cancel out). Returns (per station_id, hours covered)."""
    h = bikes_hist.dropna(subset=["bikes_available"]).sort_values("snapshot_at")
    if h.empty:
        return pd.Series(dtype=float), 0.0
    hours = (h["snapshot_at"].max() - h["snapshot_at"].min()).total_seconds() / 3600
    if hours <= 0:
        return pd.Series(dtype=float), 0.0
    g = h.groupby("station_id")
    moves = g["bikes_available"].apply(lambda s: s.diff().abs().sum())
    span = g["snapshot_at"].agg(lambda s: (s.max() - s.min()).total_seconds() / 3600)
    # a station seen for less than MIN_HISTORY_H has no reliable usage yet
    return (moves / span).where(span >= MIN_HISTORY_H), hours


# --------------------------------------------------------------------------- site model

def _xgb(n: int):
    from xgboost import XGBRegressor

    return XGBRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8,
                        colsample_bytree=0.8, min_child_weight=2, reg_lambda=3.0, n_jobs=2, random_state=0)


def fit_site_model(stations: pd.DataFrame, X_st: pd.DataFrame, turnover: pd.Series, hours: float):
    """Returns (model or None, SiteModel card)."""
    y = stations["station_id"].map(turnover)
    ok = y.notna().to_numpy()
    card = SiteModel(method="heuristic", stations=int(ok.sum()), history_hours=round(hours, 1))
    if hours < MIN_HISTORY_H or ok.sum() < 12 or np.nanstd(y[ok]) == 0:
        why = (f"needs {MIN_HISTORY_H:g} h of bike history to measure how much each station is used (has {hours:.1f} h)"
               if hours < MIN_HISTORY_H else
               f"needs at least 12 stations with measured use (has {int(ok.sum())})" if ok.sum() < 12 else
               "station use does not vary yet")
        card.note = why + "; places are ranked by a transparent heuristic meanwhile"
        return None, card
    from sklearn.model_selection import KFold

    Xo, yo = X_st[ok].reset_index(drop=True), np.log1p(y[ok].to_numpy(dtype=float))
    pred = np.zeros(len(yo))
    for tr, te in KFold(n_splits=min(5, len(yo)), shuffle=True, random_state=0).split(Xo):
        m = _xgb(len(tr)).fit(Xo.iloc[tr], yo[tr])
        pred[te] = m.predict(Xo.iloc[te])
    ss = ((yo - yo.mean()) ** 2).sum()
    card.cv_r2 = round(float(1 - ((yo - pred) ** 2).sum() / ss), 2) if ss else None
    card.cv_rank_corr = round(float(pd.Series(pred).corr(pd.Series(yo), method="spearman")), 2)
    model = _xgb(len(yo)).fit(Xo, yo)
    gain = model.get_booster().get_score(importance_type="total_gain")
    card.top_features = sorted(gain, key=gain.get, reverse=True)[:4]
    card.method = "xgboost"
    trust = ("ranks stations well" if card.cv_rank_corr >= 0.5 else
             "ranks stations somewhat better than chance" if card.cv_rank_corr >= 0.2 else
             "does not yet rank stations better than chance; treat its picks as a coverage map")
    card.note = (f"trained on {card.stations} stations over {hours:.1f} h of history; on stations it did not see, "
                 f"it {trust} (rank correlation {card.cv_rank_corr:+.2f})")
    return model, card


def _heuristic(X: pd.DataFrame) -> np.ndarray:
    r = lambda s: s.rank(pct=True).fillna(0.5).to_numpy()  # noqa: E731
    return 0.55 * r(X["transit_vehicles"]) + 0.15 * r(X["transit_routes"]) + 0.15 * r(X["parking_pressure"]) \
        + 0.15 * r(-X["km_from_centre"])


def candidate_grid(traffic: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    """Grid points inside the served city: near public transport (so not fields or forest)."""
    pts_lat = pd.concat([traffic["latitude"], stations["latitude"]]) if len(traffic) else stations["latitude"]
    pts_lon = pd.concat([traffic["longitude"], stations["longitude"]]) if len(traffic) else stations["longitude"]
    if pts_lat.empty:
        return pd.DataFrame(columns=["latitude", "longitude"])
    lat0, lat1 = pts_lat.quantile(0.02), pts_lat.quantile(0.98)
    lon0, lon1 = pts_lon.quantile(0.02), pts_lon.quantile(0.98)
    lats = np.arange(lat0, lat1, CANDIDATE_M / M_PER_DEG_LAT)
    lons = np.arange(lon0, lon1, CANDIDATE_M / M_PER_DEG_LON)
    g = pd.DataFrame([(a, b) for a in lats for b in lons], columns=["latitude", "longitude"])
    if len(traffic):  # keep points within ~700 m of an area buses actually run through
        busy = traffic[traffic["vehicles"] >= traffic["vehicles"].quantile(0.25)]
        d = pairwise_m(g["latitude"], g["longitude"], busy["latitude"], busy["longitude"]).min(axis=1)
        g = g[d < 700]
    return g.reset_index(drop=True)


def train_site_model(stations: pd.DataFrame, traffic: pd.DataFrame, parks: pd.DataFrame,
                     turnover: pd.Series, hours: float):
    """Fit the site model on the existing stations. Returns (model or None, SiteModel card)."""
    X_st = describe_sites(stations["latitude"], stations["longitude"], traffic, parks, stations, exclude_self=True)
    return fit_site_model(stations, X_st, turnover, hours)


def rank_new_stations(stations: pd.DataFrame, traffic: pd.DataFrame, parks: pd.DataFrame,
                      model=None, n: int = 5) -> pd.DataFrame:
    """Best places for new stations: the trained site model's demand if given, else the heuristic."""
    cand = candidate_grid(traffic, stations)
    if cand.empty:
        return cand
    Xc = describe_sites(cand["latitude"], cand["longitude"], traffic, parks, stations)
    if model is not None:
        demand = np.expm1(model.predict(Xc))
        cand["predicted_use"] = demand.round(1)
        strength = pd.Series(demand).rank(pct=True).to_numpy()
    else:
        strength = _heuristic(Xc)
        cand["predicted_use"] = np.nan
    gap = np.clip((Xc["dist_bike_m"].to_numpy() - WALK_M) / (GAP_FULL_M - WALK_M), 0, 1)
    cand["score"] = strength * gap
    cand = pd.concat([cand, Xc], axis=1)
    cand = cand[cand["dist_bike_m"] > WALK_M + 100].sort_values("score", ascending=False)
    picks = []
    for _, r in cand.iterrows():
        if all(dist_m(r["latitude"], r["longitude"], p["latitude"], p["longitude"]) >= MIN_SEPARATION_M for p in picks):
            picks.append(r)
        if len(picks) == n:
            break
    return pd.DataFrame(picks)


# --------------------------------------------------------------------------- corridors / hubs

def slow_corridors(traffic_hist: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Areas where many vehicles on many routes move slowly, averaged over the history."""
    if traffic_hist.empty:
        return traffic_hist
    g = traffic_hist.groupby("cell").agg(
        latitude=("latitude", "first"), longitude=("longitude", "first"),
        vehicles=("vehicles", "mean"), routes=("routes", "max"), mean_speed=("mean_speed", "mean"),
        snapshots=("vehicles", "size"))
    total = traffic_hist["snapshot_at"].nunique() if "snapshot_at" in traffic_hist else 1
    g = g[(g["snapshots"] >= 0.5 * total) & (g["routes"] >= 2)]  # served all the time, more than one line
    if g.empty:
        return g
    sp = traffic_hist.dropna(subset=["mean_speed"])
    if sp.empty:
        return sp
    city = float(np.average(sp["mean_speed"], weights=sp["vehicles"]))
    g["city_speed"] = round(city, 1)
    g["slowness"] = np.clip(1 - g["mean_speed"] / max(city, 1e-6), 0, None)
    g["score"] = g["vehicles"] * np.sqrt(g["routes"]) * g["slowness"]
    return g[g["slowness"] > 0.1].sort_values("score", ascending=False).head(n).reset_index()


def transit_gaps(stations: pd.DataFrame, turnover: pd.Series, traffic: pd.DataFrame, parks: pd.DataFrame,
                 n: int = 4) -> pd.DataFrame:
    """Places with measured demand but little public transport: busy bike stations
    (turnover) and car parks that fill up (occupancy), where few vehicles and
    routes pass nearby. Demand and supply are both ranked within the city, so
    the score is 'high demand percentile x low supply percentile'."""
    if traffic.empty:
        return pd.DataFrame()
    sites = []
    if len(stations) and len(turnover):
        st = stations.assign(demand=stations["station_id"].map(turnover)).dropna(subset=["demand"])
        sites.append(pd.DataFrame({"name": st["station"], "kind": "bike station", "latitude": st["latitude"],
                                   "longitude": st["longitude"], "demand": st["demand"],
                                   "demand_pct": st["demand"].rank(pct=True)}))
    if len(parks) and "occupancy_pct" in parks:
        pk = parks.dropna(subset=["occupancy_pct"])
        sites.append(pd.DataFrame({"name": pk["car_park"], "kind": "car park", "latitude": pk["latitude"],
                                   "longitude": pk["longitude"], "demand": pk["occupancy_pct"],
                                   "demand_pct": pk["occupancy_pct"].rank(pct=True)}))
    if not sites:
        return pd.DataFrame()
    s = pd.concat(sites, ignore_index=True).dropna(subset=["latitude", "longitude"])
    X = describe_sites(s["latitude"], s["longitude"], traffic, pd.DataFrame(), pd.DataFrame())
    s["transit_vehicles"], s["transit_routes"] = X["transit_vehicles"].values, X["transit_routes"].values
    s["supply_pct"] = s["transit_vehicles"].round(1).rank(pct=True)  # ~0 vs ~0 is a tie, not an order
    s["score"] = s["demand_pct"] * (1 - s["supply_pct"])
    s = s[(s["demand_pct"] > 0.5) & (s["supply_pct"] <= 0.4)].sort_values("score", ascending=False)
    picks = []
    for _, r in s.iterrows():
        if all(dist_m(r["latitude"], r["longitude"], p["latitude"], p["longitude"]) >= MIN_SEPARATION_M for p in picks):
            picks.append(r)
        if len(picks) == n:
            break
    return pd.DataFrame(picks).reset_index(drop=True)


def busy_car_parks(parking_hist: pd.DataFrame) -> pd.DataFrame:
    h = parking_hist.dropna(subset=["occupancy_pct"])
    if h.empty:
        return h
    g = h.groupby("car_park").agg(latitude=("latitude", "first"), longitude=("longitude", "first"),
                                  capacity=("capacity", "max"),
                                  full_share=("occupancy_pct", lambda s: float((s >= 95).mean())),
                                  mean_occupancy=("occupancy_pct", "mean"))
    return g.reset_index().sort_values("full_share", ascending=False)
