"""Forecasting, planning and local question answering on synthetic history.

The history files use the exact format the recorder writes, with a daily
pattern the models should learn. Values are made up.

The `env` fixture fits the models explicitly (train_forecast / train_site,
what scripts/train.py does): the server itself never fits unless
ML_AUTO_TRAIN is on.
"""
import json
from datetime import datetime, timedelta, timezone

import httpx
import numpy as np
import pytest

from app.explain.qa import QA, classify, horizon, match_name, route_of
from app.ml import traffic
from app.ml import forecast as fc
from app.ml.engine import CLUJ_FEEDS, MobilityML
from app.config import Settings
from app.pipeline import Pipeline
from app.sources.endpoint_source import EndpointSource
from tests.test_endpoints import VEHICLES, make

START = datetime.now(timezone.utc).replace(second=0, microsecond=0) - timedelta(days=3)
STEP = timedelta(minutes=10)
N = 3 * 24 * 6  # 3 days every 10 min
rng = np.random.default_rng(0)


def daily(t, peak=9.0, width=3.0):
    h = t.hour + t.minute / 60
    return np.exp(-0.5 * ((h - peak) / width) ** 2)


def parking_snap(t):
    out = []
    for name, lat, lon, cap, peak in (("Parking Centru", 46.770, 23.590, 300, 11), ("Parcare Est", 46.775, 23.62, 120, 17)):
        def free_at(tt):
            return int(cap * (1 - 0.95 * daily(tt, peak)))
        free = max(0, free_at(t) + int(rng.integers(-3, 4)))
        net = free_at(t - timedelta(minutes=15)) - free_at(t)
        detalii = {"in5min": str(max(net, 0) // 3), "out5min": str(max(-net, 0) // 3), "in10min": "0", "out10min": "0",
                   "in15min": str(max(net, 0)), "out15min": str(max(-net, 0)), "actualizare": t.strftime("%Y-%m-%d %H:%M:%S")}
        out.append({"denumire": name, "lat": str(lat), "lon": str(lon), "capacitate": cap, "locuri_libere": free,
                    "detalii": detalii})
    return out


STATIONS = [(f"Statie {i}", 46.76 + 0.004 * (i % 4), 23.57 + 0.006 * (i // 4)) for i in range(16)]


def bikes_snap(t):
    out = []
    for i, (name, lat, lon) in enumerate(STATIONS):
        busy = 1 + (i % 4)  # stations differ in how much they are used
        bikes = int(np.clip(10 - busy * 2.4 * daily(t, 8 + i % 3) + rng.integers(-1, 2), 0, 20))
        out.append({"Id": str(200 + i), "Statie": name, "Nr_porti_cu_bicicleta": str(bikes),
                    "Nr_porti_fara_bicicleta": str(20 - bikes), "Nr_porti_service": "0", "IsActive": "1",
                    "Longitude": str(lon), "Latitude": str(lat)})
    return out


def traffic_snap(t):
    cells = []
    for k in range(6):
        slow = 0.6 if k == 0 else 0.15  # area 0 crawls at rush hour
        speed = 22 * (1 - slow * daily(t, 8, 1.5)) + rng.normal(0, 0.5)
        cells.append({"cell": f"0_{k}", "latitude": 46.7705, "longitude": 23.5897 + 0.013 * k,
                      "vehicles": 9 if k == 0 else 4, "moving": 5, "mean_speed": round(speed, 1),
                      "moving_speed": round(speed + 3, 1), "routes": 6 if k == 0 else 2})
    return cells


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ml")
    end = START + (N - 1) * STEP
    live = {"tok-v": VEHICLES, "tok-b": bikes_snap(end), "tok-p": parking_snap(end)}  # live feed = latest history
    s = Settings(_env_file=None, data_source="endpoints", vehicles_token="tok-v", bikes_token="tok-b",
                 parking_token="tok-p", cache_dir=tmp, model_dir=tmp / "models", poll_interval_s=0)
    src = EndpointSource(s, http=httpx.Client(transport=httpx.MockTransport(
        lambda req: httpx.Response(200, json=live[req.headers["authorization"]]))))
    p = Pipeline(s, src)
    for key, fn in (("parking", parking_snap), ("bikes", bikes_snap), ("vehicles", traffic_snap)):
        with (src.dir / f"{key}.jsonl").open("w") as fh:
            for k in range(N):
                t = START + k * STEP
                fh.write(json.dumps({"t": t.isoformat(timespec="seconds"), "data": fn(t)}) + "\n")
    trainer = MobilityML(s, src, p)
    for feed in CLUJ_FEEDS:
        trainer.train_forecast(feed)
    trainer.train_site()
    ml = MobilityML(s, src, p)  # a fresh "server": it only loads what was saved
    p.extra_insights = ml.insights_for
    return s, src, p, ml


def test_traffic_summary_from_raw_feed():
    rows = traffic.summarize(VEHICLES, datetime.now(timezone.utc))
    assert rows and sum(r["vehicles"] for r in rows) == 37  # 3 offline / no-route vehicles left out
    assert {"cell", "latitude", "longitude", "mean_speed", "routes"} <= set(rows[0])


def test_parking_forecast_learns_daily_pattern(env):
    _, _, _, ml = env
    f = ml.forecast("parking")
    by_h = {m.horizon_min: m for m in f.models}
    assert by_h[60].method == "xgboost", by_h[60].note
    assert by_h[60].mae < by_h[60].baseline_mae and by_h[60].test_rows >= 30
    assert by_h[60].top_features
    assert {p.name for p in f.predictions} == {"Parking Centru", "Parcare Est"}
    for p in f.predictions:
        assert 0 <= p.forecast["+60"] <= p.capacity
    assert any("Model forecast" in i.title for i in f.insights)


def test_bikes_and_traffic_forecasts(env):
    _, _, _, ml = env
    b = ml.forecast("bikes")
    assert len(b.predictions) == len(STATIONS)
    assert any(m.method == "xgboost" for m in b.models)
    t = ml.forecast("vehicles")
    assert t.unit == "km/h" and len(t.predictions) == 6
    assert any(m.method == "xgboost" for m in t.models), [m.note for m in t.models]


def test_server_never_fits_without_a_trained_model(tmp_path, monkeypatch):
    s, src, p, _ = make(tmp_path)
    src.fetch("parking")
    monkeypatch.setattr(fc, "train_all", lambda *a, **k: pytest.fail("the server must not fit models"))
    ml = MobilityML(s, src, p)
    f = ml.forecast("parking")
    assert all(m.method == "persistence" and "no trained model yet" in m.note and m.trained_at is None for m in f.models)
    assert all(pr.forecast["+30"] == pr.now for pr in f.predictions)
    assert "No trained forecast model yet" in f.insights[0].title
    assert ml.status()["parking"]["trained_at"] is None


def test_too_little_history_trains_to_no_change(tmp_path):
    s, src, p, _ = make(tmp_path)
    src.fetch("parking")
    ml = MobilityML(s, src, p)
    ml.train_forecast("parking")
    f = ml.forecast("parking")
    assert all(m.method == "persistence" and "needs" in m.note and m.trained_at for m in f.models)
    assert "not used yet" in f.insights[0].title


def test_saved_models_are_loaded(env):
    s, _, _, ml = env
    assert (s.model_dir / "forecast_parking.joblib").exists() and (s.model_dir / "bike_sites.joblib").exists()
    st = ml.status()
    assert st["parking"]["trained_at"] and st["bike_sites"]["method"] == "xgboost"


def test_plan_recommends_stations_lanes_and_hubs(env):
    _, _, _, ml = env
    plan = ml.plan()
    kinds = {r.kind for r in plan.recommendations}
    assert plan.site_model.method == "xgboost" and plan.site_model.cv_rank_corr is not None
    assert "new_bike_station" in kinds
    assert plan.site_model.trained_at
    lanes = [r for r in plan.recommendations if r.kind == "bus_or_bike_lane"]
    assert lanes and lanes[0].evidence["routes"] == 6  # the area that crawls at rush hour
    for r in plan.recommendations:
        if r.kind == "new_bike_station":
            assert r.evidence["dist_bike_m"] > 300 and r.map_url.startswith("https://www.openstreetmap.org/")
    assert plan.map["stations"] and plan.map["recommendations"]


def test_transit_gaps_pair_demand_with_low_supply():
    import pandas as pd
    from app.ml import planning
    stations = pd.DataFrame({"station_id": [1, 2, 3, 4], "station": ["Busy far", "Quiet far", "Busy centre", "Quiet centre"],
                             "latitude": [46.80, 46.74, 46.7701, 46.7705], "longitude": [23.65, 23.52, 23.5897, 23.5905]})
    turnover = pd.Series({1: 9.0, 2: 0.5, 3: 9.5, 4: 0.4})
    area = pd.DataFrame({"latitude": [46.7701, 46.7710], "longitude": [23.5897, 23.5920], "vehicles": [20, 15],
                         "routes": [8, 6], "mean_speed": [15.0, 18.0]})
    gaps = planning.transit_gaps(stations, turnover, area, pd.DataFrame())
    assert list(gaps["name"]) == ["Busy far"]  # busy and unserved; the busy centre station has buses


def test_report_includes_forecast_findings(env):
    _, _, p, _ = env
    r = p.analyze("parking")
    assert any(i.kind == "forecast" for i in r.insights)
    assert "spaces free" in r.summary


@pytest.mark.parametrize("q,intent", [
    ("Is there any space left at Parking Centru?", "parking_now"),
    ("will parking centru be full in an hour", "parking_forecast"),
    ("where do I find a bike", "bikes_now"),
    ("where can I drop off my bike", "docks_now"),
    ("which stations need bikes brought in", "rebalance"),
    ("where would a new bike sharing station make sense", "plan_bike_stations"),
    ("which streets need a bus lane", "plan_lanes"),
    ("where should a new bus stop be added", "plan_transit"),
    ("how many trolleybuses run on line 25", "route_status"),
    ("how accurate are the predictions", "model_info"),
])
def test_intents(q, intent):
    assert classify(q)[0] == intent


def test_entities():
    assert match_name("will piata detunata run out of bikes", ["Piata Detunata", "Biblioteca Centrala"]) == "Piata Detunata"
    assert match_name("bikes at the airport", ["Piata Detunata", "Biblioteca Centrala"]) is None
    assert route_of("how many buses on line 24?") == "24"
    assert horizon("in 45 minutes") == 60 and horizon("in an hour") == 60 and horizon("full?") == 30


def test_answers_use_data_and_models(env):
    _, _, p, ml = env
    qa = QA(p, ml)
    rep = p.analyze("parking")
    a = qa.answer("will Parking Centru be full in 60 minutes?", "parking", rep)
    assert a.source == "ml" and "Parking Centru" in a.answer and "Model forecast" in a.answer
    a = qa.answer("how many buses on line 21", "vehicles", p.analyze("vehicles"))
    assert "Line **21**" in a.answer
    a = qa.answer("where should new bike stations be built?", "bikes", p.analyze("bikes"))
    assert "New bike station" in a.answer
    assert qa.answer("zzz qqq", "parking", rep).source == "rules"
