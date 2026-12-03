"""Reads datasets from a local folder. Used until the pilot datasets are
reachable through the connector, and for tests/demos."""
from __future__ import annotations

import json
import mimetypes
from pathlib import Path

from app.models import DatasetInfo
from app.sources.base import RawData

SUPPORTED = {".csv", ".json", ".jsonl", ".ndjson", ".xlsx", ".parquet", ".tsv", ".geojson", ".xml"}


class LocalSource:
    name = "local"

    def __init__(self, folder: Path):
        self.folder = folder

    def _files(self) -> list[Path]:
        if not self.folder.exists():
            return []
        return sorted(p for p in self.folder.iterdir()
                      if p.suffix.lower() in SUPPORTED and not p.name.endswith(".meta.json"))

    def _meta(self, p: Path) -> dict:
        side = p.with_suffix(p.suffix + ".meta.json")
        if side.exists():
            return json.loads(side.read_text())
        return {}

    def list_datasets(self) -> list[DatasetInfo]:
        out = []
        for p in self._files():
            meta = self._meta(p)
            out.append(
                DatasetInfo(
                    id=p.name,
                    title=meta.get("title", p.stem.replace("_", " ").title()),
                    source=self.name,
                    description=meta.get("description"),
                    media_type=mimetypes.guess_type(p.name)[0],
                    extra={k: v for k, v in meta.items() if k not in ("title", "description")},
                )
            )
        return out

    def fetch(self, dataset_id: str) -> RawData:
        p = (self.folder / dataset_id).resolve()
        if p.parent != self.folder.resolve() or not p.exists():
            raise FileNotFoundError(dataset_id)
        return RawData(p.read_bytes(), mimetypes.guess_type(p.name)[0] or "application/octet-stream", p.name)
