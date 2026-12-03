"""The connector flow against a fake EDC management API + data plane."""
import json

import httpx

from app.config import Settings
from app.connector.edc_client import EDCClient
from app.sources.connector_source import ConnectorSource

MGMT = "http://cp:8081/api/management"


def fake_edc():
    state = {"polls": 0, "calls": []}

    def handler(req: httpx.Request) -> httpx.Response:
        path, method = req.url.path, req.method
        state["calls"].append((method, path))
        body = json.loads(req.content) if req.content else None
        if path.endswith("/v3/contractagreements/request"):
            return httpx.Response(200, json=[{"@id": "agr-1", "edc:assetId": "soil-data", "providerId": "prov"}])
        if path.endswith("/v3/contractagreements/agr-1"):
            return httpx.Response(200, json={"@id": "agr-1", "assetId": "soil-data", "providerId": "prov"})
        if path.endswith("/v3/contractagreements/agr-1/negotiation"):
            return httpx.Response(200, json={"@id": "neg-1", "counterPartyAddress": "https://prov/api/dsp"})
        if path.endswith("/v3/transferprocesses") and method == "POST":
            assert body["contractId"] == "agr-1"
            assert body["transferType"] == "HttpData-PULL"
            assert body["counterPartyAddress"] == "https://prov/api/dsp"
            assert req.headers["X-Api-Key"] == "secret"
            return httpx.Response(200, json={"@id": "tp-1"})
        if path.endswith("/v3/transferprocesses/tp-1/state"):
            state["polls"] += 1
            return httpx.Response(200, json={"state": "REQUESTED" if state["polls"] < 2 else "STARTED"})
        if path.endswith("/v3/edrs/tp-1/dataaddress"):
            return httpx.Response(200, json={"endpoint": "http://dp/public", "authorization": "tok"})
        if req.url.host == "dp":
            assert req.headers["Authorization"] == "tok"
            return httpx.Response(200, text="date;value\n01/02/2026;1,5\n02/02/2026;2,5\n",
                                  headers={"content-type": "text/csv"})
        return httpx.Response(404, text=f"unexpected {method} {path}")

    return httpx.MockTransport(handler), state


def test_full_transfer_flow(tmp_path):
    transport, state = fake_edc()
    s = Settings(data_source="connector", connector_management_url=MGMT, connector_api_key="secret",
                 cache_dir=tmp_path, transfer_poll_interval_s=0)
    client = EDCClient(MGMT, api_key="secret", transport=transport)
    src = ConnectorSource(s, client)

    ds = src.list_datasets()
    assert [d.id for d in ds] == ["agr-1"]
    assert ds[0].title == "soil-data"  # 'edc:' prefix stripped

    raw = src.fetch("agr-1")
    assert raw.media_type == "text/csv"
    assert b"1,5" in raw.content
    assert state["polls"] == 2

    # Second fetch is served from cache: no new transfer
    n = len(state["calls"])
    src.fetch("agr-1")
    assert len(state["calls"]) == n
