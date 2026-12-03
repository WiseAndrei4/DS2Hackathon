import os

os.environ["DATA_SOURCE"] = "local"

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

client = TestClient(app)


def test_health_and_ui():
    assert client.get("/health").json()["status"] == "ok"
    assert "DS2 Insight Agent" in client.get("/").text


def test_analyze_every_sample():
    ds = client.get("/api/datasets").json()
    assert len(ds) >= 3
    for d in ds:
        r = client.post(f"/api/datasets/{d['id']}/analyze", json={"persona": "city_officer"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["rows"] > 0 and body["summary"]


def test_csv_export_and_404():
    d = client.get("/api/datasets").json()[0]["id"]
    r = client.get(f"/api/datasets/{d}/normalized.csv")
    assert r.status_code == 200 and r.text.count("\n") > 10
    assert client.post("/api/datasets/nope.csv/analyze").status_code == 404
    assert client.post("/api/datasets/..%2F..%2Fetc%2Fpasswd/analyze").status_code == 404


def test_ask_is_answered_locally():
    d = client.get("/api/datasets").json()[0]["id"]
    r = client.post(f"/api/datasets/{d}/ask", json={"question": "what is the data quality?"})
    assert r.status_code == 200 and r.json()["source"] == "ml" and "quality score" in r.json()["answer"]


def test_ml_endpoints_need_the_feeds():
    assert client.get("/api/forecast/nope").status_code == 404
    assert client.get("/api/plan").status_code == 400  # local sample files are not the Cluj feeds


def test_every_explanation_topic():
    for d in client.get("/api/datasets").json():
        ts = client.get(f"/api/datasets/{d['id']}/topics").json()
        assert [t["id"] for t in ts] == ["about", "analysis"]
        for t in ts + [{"id": k} for k in ("overview", "fields", "quality", "findings", "anomalies")]:
            r = client.post(f"/api/datasets/{d['id']}/explain", json={"topic": t["id"]})
            assert r.status_code == 200, r.text
            assert len(r.json()["answer"]) > 50
            for c in r.json()["charts"]:
                assert c["type"] in ("bar", "line", "map") and c["title"]
        about = client.post(f"/api/datasets/{d['id']}/explain", json={"topic": "about"}).json()
        assert [s["id"] for s in about["sections"]] == ["overview", "fields", "quality"]
    assert client.post(f"/api/datasets/{d['id']}/explain", json={"topic": "nope"}).status_code == 404
