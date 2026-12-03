"""Data source abstraction: the pipeline never cares where bytes come from."""
from __future__ import annotations

from typing import Protocol

from app.models import DatasetInfo


class RawData:
    def __init__(self, content: bytes, media_type: str, filename: str | None = None):
        self.content = content
        self.media_type = media_type
        self.filename = filename


class DataSource(Protocol):
    name: str

    def list_datasets(self) -> list[DatasetInfo]: ...

    def fetch(self, dataset_id: str) -> RawData: ...
