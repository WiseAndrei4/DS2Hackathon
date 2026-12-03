"""Pulls datasets through the DS2 connector.

Each contract agreement held by our consumer connector is one dataset.
Transferred payloads are cached on disk, so the agent doesn't re-run a
transfer for every request.
"""
from __future__ import annotations

import hashlib
import json
import logging
import tempfile
from pathlib import Path

from app.config import Settings
from app.connector.edc_client import ConnectorError, EDCClient
from app.models import DatasetInfo
from app.sources.base import RawData

log = logging.getLogger(__name__)


class ConnectorSource:
    name = "connector"

    def __init__(self, settings: Settings, client: EDCClient | None = None):
        self.s = settings
        self.client = client or EDCClient(
            settings.connector_management_url,
            api_key=settings.connector_api_key,
            api_key_header=settings.connector_api_key_header,
            verify_tls=settings.connector_verify_tls,
        )
        self.cache = settings.cache_dir
        try:
            self.cache.mkdir(parents=True, exist_ok=True)
        except PermissionError:
            # hostPath volumes are created root-owned; we run as non-root.
            self.cache = Path(tempfile.gettempdir()) / "ds2insight-cache"
            self.cache.mkdir(parents=True, exist_ok=True)
            log.warning("cache dir %s not writable, using %s (not persistent)", settings.cache_dir, self.cache)

    def list_datasets(self) -> list[DatasetInfo]:
        out = []
        for a in self.client.list_agreements():
            agreement_id = a.get("@id")
            asset_id = a.get("assetId", "unknown")
            out.append(
                DatasetInfo(
                    id=agreement_id,
                    title=asset_id,
                    source=self.name,
                    description=f"Contract agreement with {a.get('providerId', 'provider')}",
                    extra={"assetId": asset_id, "providerId": a.get("providerId"),
                           "signingDate": a.get("contractSigningDate")},
                )
            )
        return out

    def _cache_paths(self, agreement_id: str):
        h = hashlib.sha256(agreement_id.encode()).hexdigest()[:24]
        return self.cache / f"{h}.bin", self.cache / f"{h}.json"

    def fetch(self, dataset_id: str, refresh: bool = False) -> RawData:
        data_p, meta_p = self._cache_paths(dataset_id)
        if not refresh and data_p.exists() and meta_p.exists():
            meta = json.loads(meta_p.read_text())
            return RawData(data_p.read_bytes(), meta["media_type"], meta.get("filename"))

        agreement = self.client.get_agreement(dataset_id)
        asset_id = agreement["assetId"]
        negotiation = self.client.negotiation_for_agreement(dataset_id) or {}
        address = negotiation.get("counterPartyAddress") or self.s.provider_dsp_url
        if not address:
            raise ConnectorError(
                f"cannot determine provider DSP address for agreement {dataset_id}; set PROVIDER_DSP_URL"
            )
        tp = self.client.start_transfer(
            dataset_id, asset_id, address, self.s.transfer_type,
            connector_id=agreement.get("providerId") or self.s.provider_id,
        )
        self.client.wait_for_transfer(tp, self.s.transfer_timeout_s, self.s.transfer_poll_interval_s)
        edr = self.client.get_edr(tp)
        content, media_type = self.client.fetch(edr)

        data_p.write_bytes(content)
        meta_p.write_text(json.dumps({"media_type": media_type, "filename": asset_id, "transfer": tp}))
        log.info("fetched %d bytes for agreement %s (asset %s)", len(content), dataset_id, asset_id)
        return RawData(content, media_type, asset_id)
