import os

os.environ["DATA_SOURCE"] = "local"
os.environ["ANTHROPIC_API_KEY"] = ""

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
        r = client.post(f"/api/datasets/{d['id']}/analyze", json={"persona": "farmer"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["rows"] > 0 and body["summary"]
        assert body["summary_source"] == "rules"


def test_csv_export_and_404():
    d = client.get("/api/datasets").json()[0]["id"]
    r = client.get(f"/api/datasets/{d}/normalized.csv")
    assert r.status_code == 200 and r.text.count("\n") > 10
    assert client.post("/api/datasets/nope.csv/analyze").status_code == 404
    assert client.post("/api/datasets/..%2F..%2Fetc%2Fpasswd/analyze").status_code == 404


def test_ask_without_llm():
    d = client.get("/api/datasets").json()[0]["id"]
    r = client.post(f"/api/datasets/{d}/ask", json={"question": "what is the max?"})
    assert r.status_code == 200 and r.json()["source"] == "rules"
