"""Thin client for the DS2 connector (Eclipse EDC) Management API v3.

In the hackathon, offers are already negotiated: our consumer connector holds
contract agreements. The flow the agent runs is therefore:

    list agreements -> start transfer (HttpData-PULL) -> wait for STARTED
    -> fetch EDR (endpoint + token) -> GET the data from the provider data plane

Endpoint shapes follow EDC's Management API v3. The DS2 v21 connector chart
exposes it on port 8081 under /api/management (see helmtemplates
charts/ds2connectorv21). Adjust paths here if the deployed version differs.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx

log = logging.getLogger(__name__)

EDC_CONTEXT = {"@vocab": "https://w3id.org/edc/v0.0.1/ns/"}
DSP_PROTOCOL = "dataspace-protocol-http"


class ConnectorError(RuntimeError):
    pass


@dataclass
class DataAddress:
    endpoint: str
    authorization: str | None
    auth_key: str = "Authorization"
    raw: dict[str, Any] | None = None


def _strip_ns(obj: Any) -> Any:
    """Drop JSON-LD prefixes ('edc:', 'dcat:' ...) so callers can use plain keys."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            key = k.split(":", 1)[1] if ":" in k and not k.startswith("@") and not k.startswith("http") else k
            if k.startswith("https://w3id.org/edc/v0.0.1/ns/"):
                key = k.rsplit("/", 1)[1]
            out[key] = _strip_ns(v)
        return out
    if isinstance(obj, list):
        return [_strip_ns(v) for v in obj]
    return obj


class EDCClient:
    def __init__(
        self,
        management_url: str,
        api_key: str | None = None,
        api_key_header: str = "X-Api-Key",
        verify_tls: bool = True,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ):
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers[api_key_header] = api_key
        self.base = management_url.rstrip("/")
        self._http = httpx.Client(
            headers=headers, verify=verify_tls, timeout=timeout, transport=transport
        )
        self._verify = verify_tls
        self._transport = transport

    # -- low level -----------------------------------------------------------
    def _req(self, method: str, path: str, json: Any = None) -> Any:
        url = f"{self.base}{path}"
        try:
            r = self._http.request(method, url, json=json)
        except httpx.HTTPError as e:
            raise ConnectorError(f"{method} {url} failed: {e}") from e
        if r.status_code >= 400:
            raise ConnectorError(f"{method} {url} -> {r.status_code}: {r.text[:500]}")
        return _strip_ns(r.json()) if r.content else None

    @staticmethod
    def _query(filter_expr: list[dict] | None = None, limit: int = 200) -> dict:
        q: dict[str, Any] = {"@context": EDC_CONTEXT, "@type": "QuerySpec", "offset": 0, "limit": limit}
        if filter_expr:
            q["filterExpression"] = filter_expr
        return q

    # -- catalog (only needed if we ever negotiate ourselves) ----------------
    def request_catalog(self, counter_party_address: str, counter_party_id: str | None = None) -> dict:
        body = {
            "@context": EDC_CONTEXT,
            "@type": "CatalogRequest",
            "counterPartyAddress": counter_party_address,
            "protocol": DSP_PROTOCOL,
            "querySpec": {"offset": 0, "limit": 200},
        }
        if counter_party_id:
            body["counterPartyId"] = counter_party_id
        return self._req("POST", "/v3/catalog/request", body)

    # -- agreements & negotiations -------------------------------------------
    def list_agreements(self) -> list[dict]:
        return self._req("POST", "/v3/contractagreements/request", self._query()) or []

    def get_agreement(self, agreement_id: str) -> dict:
        return self._req("GET", f"/v3/contractagreements/{agreement_id}")

    def list_negotiations(self) -> list[dict]:
        return self._req("POST", "/v3/contractnegotiations/request", self._query()) or []

    def negotiation_for_agreement(self, agreement_id: str) -> dict | None:
        try:
            return self._req("GET", f"/v3/contractagreements/{agreement_id}/negotiation")
        except ConnectorError:
            for n in self.list_negotiations():
                if n.get("contractAgreementId") == agreement_id:
                    return n
        return None

    # -- transfers -------------------------------------------------------------
    def start_transfer(
        self,
        agreement_id: str,
        asset_id: str,
        counter_party_address: str,
        transfer_type: str = "HttpData-PULL",
        connector_id: str | None = None,
    ) -> str:
        body = {
            "@context": EDC_CONTEXT,
            "@type": "TransferRequest",
            "assetId": asset_id,
            "contractId": agreement_id,
            "counterPartyAddress": counter_party_address,
            "protocol": DSP_PROTOCOL,
            "transferType": transfer_type,
        }
        if connector_id:
            body["connectorId"] = connector_id
        res = self._req("POST", "/v3/transferprocesses", body)
        return res["@id"]

    def transfer_state(self, transfer_id: str) -> str:
        return self._req("GET", f"/v3/transferprocesses/{transfer_id}/state").get("state", "UNKNOWN")

    def wait_for_transfer(self, transfer_id: str, timeout: float, interval: float) -> str:
        deadline = time.monotonic() + timeout
        while True:
            state = self.transfer_state(transfer_id)
            log.info("transfer %s state=%s", transfer_id, state)
            if state in ("STARTED", "COMPLETED"):
                return state
            if state in ("TERMINATED", "DEPROVISIONED", "SUSPENDED"):
                raise ConnectorError(f"transfer {transfer_id} ended in state {state}")
            if time.monotonic() > deadline:
                raise ConnectorError(f"transfer {transfer_id} not ready after {timeout}s (state {state})")
            time.sleep(interval)

    def get_edr(self, transfer_id: str, retries: int = 10, interval: float = 1.0) -> DataAddress:
        last: Exception | None = None
        for _ in range(retries):
            try:
                d = self._req("GET", f"/v3/edrs/{transfer_id}/dataaddress")
                return DataAddress(
                    endpoint=d["endpoint"],
                    authorization=d.get("authorization"),
                    auth_key=d.get("authKey", "Authorization"),
                    raw=d,
                )
            except (ConnectorError, KeyError) as e:  # EDR is created asynchronously
                last = e
                time.sleep(interval)
        raise ConnectorError(f"no EDR for transfer {transfer_id}: {last}")

    # -- data plane ----------------------------------------------------------
    def fetch(self, addr: DataAddress, path: str = "", params: dict | None = None) -> tuple[bytes, str]:
        headers = {}
        if addr.authorization:
            headers[addr.auth_key] = addr.authorization
        url = addr.endpoint.rstrip("/") + (f"/{path.lstrip('/')}" if path else "")
        with httpx.Client(verify=self._verify, timeout=120.0, transport=self._transport) as c:
            r = c.get(url, headers=headers, params=params)
        if r.status_code >= 400:
            raise ConnectorError(f"data plane GET {url} -> {r.status_code}: {r.text[:300]}")
        return r.content, r.headers.get("content-type", "application/octet-stream")

    def close(self) -> None:
        self._http.close()
