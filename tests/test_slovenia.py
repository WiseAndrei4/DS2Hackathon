"""Murska Sobota (Slovenia) pilot feeds, against a fake data plane.

Payloads copy the structure of the real feeds (paged {"page", "pageSize",
"total", "items"} histories; plain lists for the registers) with made-up values.
The anomaly model is stubbed out: these tests never fit a model.
"""
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from app.analysis import insights
from app.config import Settings
from app.connector.edc_client import ConnectorError
from app.pipeline import Pipeline
from app.sources.endpoint_source import EndpointSource

NOW = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)


def iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


TRAFFIC = [{"time": iso(NOW - timedelta(hours=h)), "entity_id": c, "count": float(10 + c % 7 + (40 if 7 <= (NOW - timedelta(hours=h)).hour <= 9 else 0))}
           for h in range(240) for c in (5426, 5427, 5428, 5429, 5430)]  # newest first, like order=desc
AIR = [{"time": iso(NOW - timedelta(hours=h)), "entity_id": s, "pm1": None, "pm10": 30.0 + s % 5, "pm25": 20.0,
        "o3": None, "no2": 11.0 if s == 5408 else None} for h in range(48) for s in (5408, 5409)]
# a station that breaks the EU limit and reports two hours behind the others
AIR += [{"time": iso(NOW - timedelta(hours=h)), "entity_id": 5610, "pm1": 40.0, "pm10": 80.0, "pm25": 60.0,
         "o3": None, "no2": None} for h in range(2, 48)]
AIR[0]["pm10"] = 6630.0  # a sensor fault, as seen on the real feed
BIKES = [{"id": "5707", "name": "Moravske Toplice - Terme Vivat", "totalSlotNumber": 10},
         {"id": "5708", "name": "Murska Sobota - Trg zmage", "totalSlotNumber": 12},
         {"id": "5709", "name": "Murska Sobota - Park", "totalSlotNumber": 5}]
STREETS = [{"id": 25, "naziv": "Cvetna ulica", "naselje": "Bakovci"}, {"id": 26, "naziv": "Kroška ulica", "naselje": "Bakovci"},
           {"id": 27, "naziv": "Slovenska ulica", "naselje": "Murska Sobota"},
           {"id": 28, "naziv": "Ulica Štefana Kovača", "naselje": "Murska Sobota"},
           {"id": 29, "naziv": "Trg zmage", "naselje": "Murska Sobota"}]
DISTRICTS = [{"id": 5410, "naziv": "Center"}, {"id": 5411, "naziv": "Ledava"}]
SETTLEMENTS = [{"id": 2, "naziv": "Bakovci", "ulice": True}, {"id": 3, "naziv": "Kupšinci", "ulice": False},
               {"id": 5, "naziv": "Murska Sobota", "ulice": True}]
PAGED = {"t-traffic": TRAFFIC, "t-air": AIR}
LISTS = {"t-bikes": BIKES, "t-streets": STREETS, "t-districts": DISTRICTS, "t-settlements": SETTLEMENTS, "t-geo": None}


@pytest.fixture(autouse=True)
def no_fitting(monkeypatch):
    monkeypatch.setattr(insights, "detect_anomalies", lambda *a, **k: ([], []))


def make(tmp_path, **kw):
    seen = []

    def handler(req: httpx.Request):
        tok = req.headers.get("authorization")
        seen.append((req.url.host, tok, dict(req.url.params)))
        if tok in PAGED:
            rows, page, size = PAGED[tok], int(req.url.params["page"]), int(req.url.params["pageSize"])
            return httpx.Response(200, json={"page": page, "pageSize": size, "total": len(rows),
                                             "items": rows[(page - 1) * size: page * size]})
        if tok in LISTS:
            return httpx.Response(200, json=LISTS[tok])
        return httpx.Response(401)

    s = Settings(_env_file=None, data_source="endpoints", vehicles_token="tok-v",
                 si_dataplane_url="https://si.example/api/public", si_traffic_token="t-traffic", si_air_token="t-air",
                 si_bikes_token="t-bikes", si_streets_token="t-streets", si_districts_token="t-districts",
                 si_settlements_token="t-settlements", si_geo_token="t-geo",
                 cache_dir=tmp_path, model_dir=tmp_path / "models", poll_interval_s=0, **kw)
    src = EndpointSource(s, http=httpx.Client(transport=httpx.MockTransport(handler)))
    return src, Pipeline(s, src), seen


def test_regions_are_listed_without_history_for_slovenia(tmp_path):
    src, _, _ = make(tmp_path)
    by = {d.id: d.extra["region"] for d in src.list_datasets()}
    assert by["vehicles"] == by["vehicles@history"] == "cluj"
    si = [k for k, r in by.items() if r == "murska_sobota"]
    assert si == ["si_traffic", "si_air", "si_bikes", "si_streets", "si_districts", "si_settlements", "si_geo"]
    assert not any(k.startswith("si_") and k.endswith("@history") for k in by)


def test_paged_feed_reads_newest_pages_oldest_first(tmp_path):
    src, p, seen = make(tmp_path, si_page_size=100, si_max_pages=2)
    df = p.frame("si_traffic")
    assert len(df) == 200  # 2 pages of 100, not the whole 1200-row history
    assert [s[2]["page"] for s in seen] == ["1", "2"] and all(s[2]["order"] == "desc" for s in seen)
    assert all(s[0] == "si.example" for s in seen)
    assert df["measured_at"].is_monotonic_increasing


def test_traffic_report(tmp_path):
    _, p, _ = make(tmp_path)
    r = p.analyze("si_traffic")
    assert r.dataset.extra["domain"] == "si_traffic"
    assert {"counter_id", "vehicles", "measured_at"} <= {x.name for x in r.profile}
    status = next(i for i in r.insights if "vehicles passed the 5 counters" in i.title)
    assert "against a typical" in status.title and "counter 5426" in status.detail
    assert any(i.title.startswith("Weekday rush hours: 07:00") or "rush hours" in i.title for i in r.insights)
    assert not any(i.check == "stale_data" for i in r.quality_issues)  # data is current
    assert not [i for i in r.insights if i.kind == "seasonality" and "follows a time of day pattern" in i.title]


def test_air_drops_impossible_readings(tmp_path):
    _, p, _ = make(tmp_path)
    r = p.analyze("si_air")
    assert any("impossible" in s.detail for s in r.normalization)
    assert any(i.check == "range" for i in r.quality_issues)
    assert "6630" not in " ".join(i.detail for i in r.insights)
    assert p.frame("si_air")["pm10"].max() < 1000


@pytest.mark.parametrize("key,col,rows", [("si_bikes", "docks", 3), ("si_streets", "settlement", 5),
                                          ("si_districts", "district", 2), ("si_settlements", "has_named_streets", 3)])
def test_registers(tmp_path, key, col, rows):
    _, p, _ = make(tmp_path)
    r = p.analyze(key)
    assert r.rows == rows and r.dataset.extra["domain"] == key
    assert col in {x.name for x in r.profile}
    assert r.insights


def test_bike_station_names_are_split(tmp_path):
    _, p, _ = make(tmp_path)
    df = p.frame("si_bikes")
    assert list(df["municipality"]) == ["Moravske Toplice", "Murska Sobota", "Murska Sobota"]
    assert df["station"].iloc[0] == "Terme Vivat"


def test_empty_feed_is_a_clear_error(tmp_path):
    _, p, _ = make(tmp_path)
    with pytest.raises(ConnectorError, match="not published any data"):
        p.frame("si_geo")


# --------------------------------------------------------------------------- forecasts, now, planning

def agent(tmp_path, **kw):
    from app.explain.qa import QA
    from app.explain.topics import Explainer
    from app.ml.engine import MobilityML

    src, p, seen = make(tmp_path, **kw)
    ml = MobilityML(src.s, src, p)  # MODEL_DIR is empty: forecasts are "no change", nothing is fitted
    p.extra_insights = ml.insights_for
    return ml, p, Explainer(QA(p, ml))


def test_hourly_forecast_uses_hours_and_each_stations_newest_hour(tmp_path):
    ml, _, _ = agent(tmp_path)
    f = ml.forecast("si_air")
    assert [m.horizon_min for m in f.models] == [60, 180, 360]
    assert all(m.method == "persistence" for m in f.models)
    assert {p.id for p in f.predictions} == {"5408", "5409", "5610"}  # 5610 reports 2 h behind, still forecast
    assert f.history_snapshots == 48 and set(f.predictions[0].forecast) == {"+60", "+180", "+360"}
    t = ml.forecast("si_traffic")
    assert {p.name for p in t.predictions} == {f"Counter {c}" for c in (5426, 5427, 5428, 5429, 5430)}


def test_bike_coverage_matches_stations_to_settlements(tmp_path):
    ml, _, _ = agent(tmp_path)
    cov = ml.si_coverage().set_index("settlement")
    assert cov.loc["Murska Sobota", "stations"] == 2 and cov.loc["Murska Sobota", "docks"] == 17
    assert cov.loc["Bakovci", "stations"] == 0 and cov.loc["Bakovci", "streets"] == 2
    assert cov.loc["Kupšinci", "streets"] == 0


def test_plan_for_murska_sobota(tmp_path):
    ml, _, _ = agent(tmp_path)
    p = ml.plan_si()
    kinds = {r.kind for r in p.recommendations}
    assert {"new_bike_station", "clean_air"} <= kinds
    titles = " | ".join(r.title for r in p.recommendations)
    assert "Bike docking station in Bakovci" in titles and "air station 5610" in titles
    assert "Kupšinci" in " ".join(r.detail for r in p.recommendations)  # grouped with the small villages
    assert any("PM10" in n and "traffic" in n for n in p.notes)  # traffic and air overlap here


def test_registers_get_cross_dataset_findings(tmp_path):
    _, p, _ = agent(tmp_path)
    r = p.analyze("si_settlements")
    assert any("have a bike docking station" in i.title for i in r.insights)
    assert any("largest settlement without a bike station" in i.title for i in r.insights)
    streets = p.analyze("si_streets")
    assert any(i.title.startswith("Street types:") for i in streets.insights)
    assert any("named after a person" in i.title for i in streets.insights)


@pytest.mark.parametrize("key", ["si_traffic", "si_air", "si_bikes", "si_streets", "si_settlements", "si_districts"])
def test_every_topic_explains_with_charts(tmp_path, key):
    _, p, ex = agent(tmp_path)
    r = p.analyze(key)
    assert [t["id"] for t in ex.topics(key)] == ["about", "analysis"]
    topics = [t["id"] for t in ex.parts(key)]
    assert "now" in topics and "planning" in topics
    if key in ("si_traffic", "si_air"):
        assert "forecast" in topics and "models" in topics
    analysis = ex.explain("analysis", key, r)
    parts = [s["id"] for s in analysis.sections]
    assert parts[:1] == ["now"] and "planning" in parts and "overview" not in parts
    assert all(s["text"] for s in analysis.sections)
    for t in topics:
        a = ex.explain(t, key, r)
        assert a.answer and "Cluj" not in a.answer, (t, a.answer[:200])
        if t in ("now", "planning"):
            assert a.charts, t
    assert "records and" not in r.summary  # the summary leads with findings, not the table size


def test_air_now_and_forecast_text(tmp_path):
    _, p, ex = agent(tmp_path)
    r = p.analyze("si_air")
    now = ex.explain("now", "si_air", r).answer
    assert "European Air Quality Index" in now and "Station 5610" in now and "poor" in now
    fc = ex.explain("forecast", "si_air", r).answer
    assert "1 h, 3 h and 6 h" in fc and "no change" in fc


# --------------------------------------------------------------------------- Cluj-Napoca air quality

def test_cluj_air_daily_pm10(tmp_path):
    import json
    from app.sources.base import RawData

    days = [datetime(2026, 10, 20, 12, tzinfo=timezone.utc) + timedelta(days=i) for i in range(30)]
    rows = [{"sensorId": "-1", "stamp": d.strftime("%Y-%m-%dT14:00:00") + ("+03:00" if d.month == 10 and d.day < 25 else "+02:00"),
             "type": "pm10", "value": str(60 if i == 12 else 10 + i % 7)} for i, d in enumerate(days)]
    _, p, _ = make(tmp_path)
    df = p.build(RawData(json.dumps(rows).encode(), "application/json", "air.json"))
    assert df.attrs["domain"] == "air" and "pm10" in df and "value" not in df and "type" not in df
    assert df["pm10"].max() == 60
    from app.analysis import domain
    ins = domain.CLUJ_AIR.insights(df)
    assert any("broke the EU daily limit on 1 of 30 days" in i.title for i in ins)
