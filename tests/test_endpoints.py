"""Data plane endpoints + Cluj mobility domain, against a fake data plane.

Payloads copy the structure of the real feeds (field names, string numbers,
'NA', nested `detalii`/`zone`) with made-up values.
"""
import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from app.config import Settings
from app.connector.edc_client import ConnectorError
from app.pipeline import Pipeline
from app.sources.endpoint_source import EndpointSource

NOW = datetime.now(timezone.utc)


def iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%S.000Z")


VEHICLES = [
    {"id": i, "label": "13BEO" if i == 7 else str(800 + i), "latitude": 46.77, "longitude": 23.6,
     "timestamp": iso(NOW - (timedelta(days=30) if i < 3 else timedelta(seconds=40))),
     "speed": 0 if i % 2 else 25, "route_id": None if i < 3 else 20 + i % 4, "trip_id": None if i < 3 else f"{20 + i % 4}_0",
     "vehicle_type": [3, 11, 0][i % 3], "bike_accessible": "BIKE_INACCESSIBLE",
     "wheelchair_accessible": "WHEELCHAIR_ACCESSIBLE" if i % 3 else "WHEELCHAIR_INACCESSIBLE"}
    for i in range(40)
]

BIKES = [{"Id": str(80 + i), "Statie": f"Station {i}", "Nr_porti_cu_bicicleta": str(0 if i < 2 else i % 9),
          "Nr_porti_fara_bicicleta": str(0 if i == 0 else 10 - i % 9), "Nr_porti_service": str(i % 2),
          "IsActive": "1", "Longitude": "23.6", "Latitude": "46.77"} for i in range(12)]
BIKES[0]["Nr_porti_service"] = "0"  # 0/0/0: offline station


def parking(free_main="40", hour=12):
    return [
        {"denumire": "Parking Centru", "lat": "46.76", "lon": "23.58", "capacitate": 200, "locuri_libere": free_main,
         "detalii": {"in5min": "4", "out5min": "1", "in10min": "8", "out10min": "2", "in15min": "12",
                     "out15min": "3", "actualizare": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}},
        {"denumire": "Park & Ride", "lat": "46.78", "lon": "23.68", "capacitate": 800, "locuri_libere": 600,
         "detalii": {"in5min": "0", "out5min": "0", "in10min": "1", "out10min": "0", "in15min": "1",
                     "out15min": "0", "actualizare": datetime.now().strftime("%Y-%m-%d %H:%M:%S")},
         "zone": {"Electric": {"capacitate": 30, "locuri_libere": 22}}},
        {"denumire": "Parcare Fara Date", "lat": "46.77", "lon": "23.59", "capacitate": 100, "locuri_libere": "NA",
         "detalii": {"in5min": "NA", "out5min": "NA", "in10min": "NA", "out10min": "NA", "in15min": "NA",
                     "out15min": "NA", "actualizare": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}},
    ]


FEEDS = {"tok-v": VEHICLES, "tok-b": BIKES, "tok-p": parking()}


def make(tmp_path, **kw):
    seen = []

    def handler(req: httpx.Request):
        seen.append(req.headers.get("authorization"))
        body = FEEDS.get(req.headers.get("authorization"))
        return httpx.Response(200, json=body) if body is not None else httpx.Response(401)

    s = Settings(_env_file=None, data_source="endpoints", vehicles_token="tok-v", bikes_token="tok-b", parking_token="tok-p",
                 cache_dir=tmp_path, model_dir=tmp_path / "models", poll_interval_s=0, **kw)
    src = EndpointSource(s, http=httpx.Client(transport=httpx.MockTransport(handler)))
    return s, src, Pipeline(s, src), seen


def titles(report):
    return " | ".join(i.title for i in report.insights)


def test_lists_feeds_and_sends_token(tmp_path):
    _, src, _, seen = make(tmp_path)
    ids = [d.id for d in src.list_datasets()]
    assert ids == ["vehicles", "vehicles@history", "bikes", "bikes@history", "parking", "parking@history"]
    src.fetch("parking")
    assert seen == ["tok-p"]


def test_only_configured_feeds(tmp_path):
    s = Settings(_env_file=None, data_source="endpoints", parking_token="tok-p", cache_dir=tmp_path, poll_interval_s=0)
    assert [d.id for d in EndpointSource(s).list_datasets()] == ["parking", "parking@history"]


def test_rejected_token_is_a_connector_error(tmp_path):
    _, src, _, _ = make(tmp_path)
    src.feeds["parking"].token = "expired"
    with pytest.raises(ConnectorError, match="refused"):
        src.fetch("parking")


def test_vehicles_snapshot(tmp_path):
    _, _, p, _ = make(tmp_path)
    r = p.analyze("vehicles")
    df = p.frame("vehicles")
    assert "13BEO" in set(df["vehicle_number"])  # alphanumeric fleet number kept
    assert set(df["mode"]) == {"Bus", "Trolleybus", "Tram"}
    assert df["wheelchair_accessible"].dtype == bool
    assert (df["status"] == "offline").sum() == 3
    assert "vehicles in service right now" in titles(r)
    assert not [i for i in r.insights if i.kind in ("trend", "seasonality")]  # a snapshot is not a time series
    assert any(q.check == "stale_positions" for q in r.quality_issues)
    assert not any(q.check == "missing" and q.column == "route_id" for q in r.quality_issues)


def test_bikes_snapshot(tmp_path):
    _, _, p, _ = make(tmp_path)
    r = p.analyze("bikes")
    df = p.frame("bikes")
    assert {"station", "bikes_available", "free_docks", "fill_pct"} <= set(df.columns)
    assert df.loc[df["station"] == "Station 0", "status"].item() == "no data"
    assert df.loc[df["station"] == "Station 1", "status"].item() == "empty"
    assert any(q.check == "no_live_data" for q in r.quality_issues)
    assert "bikes available" in titles(r)


def test_parking_snapshot(tmp_path):
    _, _, p, _ = make(tmp_path)
    r = p.analyze("parking")
    df = p.frame("parking").set_index("car_park")
    assert df.loc["Parking Centru", "occupancy_pct"] == 80.0
    assert df.loc["Parking Centru", "minutes_to_full"] == round(40 / (9 / 15))
    assert df.loc["Parcare Fara Date", "status"] == "no live data"
    assert "640 of 1000 spaces free" in titles(r)
    assert "could be full" in titles(r)
    assert r.quality_score >= 90  # sparse zones and the 'NA' car park are reported once, not per column
    assert [q.check for q in r.quality_issues if q.severity != "info"] == ["no_live_data"]


def test_parking_history_learns_daily_pattern(tmp_path):
    s, src, p, _ = make(tmp_path)
    start = NOW - timedelta(days=3)
    with (src.dir / "parking.jsonl").open("w") as fh:
        for k in range(3 * 24 * 4):  # 3 days every 15 min
            t = start + timedelta(minutes=15 * k)
            busy = 9 <= t.hour < 18
            fh.write(json.dumps({"t": t.isoformat(timespec="seconds"),
                                 "data": parking(free_main=str(10 if busy else 170))}) + "\n")
    r = p.analyze("parking@history")
    df = p.frame("parking@history")
    assert df.columns[0] == "snapshot_at" and df["snapshot_at"].is_monotonic_increasing
    assert len(df) == 3 * 24 * 4 * 3
    season = [i for i in r.insights if i.kind == "seasonality"]
    assert any("Occupancy" in i.title and "time of day" in i.title for i in season), titles(r)
    assert "spaces free" in titles(r)  # headline uses the latest snapshot only


def test_history_is_recorded_and_trimmed(tmp_path):
    _, src, _, _ = make(tmp_path, history_max_snapshots=5)
    for _ in range(7):
        src.fetch("parking")
    src.fetch("vehicles")  # the vehicle feed is kept as a per-area traffic summary, not whole
    lines = (src.dir / "parking.jsonl").read_text().splitlines()
    assert 5 <= len(lines) <= 6
    snap = json.loads((src.dir / "vehicles.jsonl").read_text())
    assert snap["data"] and "vehicle_number" not in snap["data"][0] and "mean_speed" in snap["data"][0]
    assert {"cell", "vehicles", "mean_speed"} <= set(json.loads(src.fetch("vehicles@history").content)[0])
