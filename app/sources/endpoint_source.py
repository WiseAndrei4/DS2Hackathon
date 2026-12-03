"""Reads the hackathon pilot datasets straight from the provider's data plane.

For the hackathon, contracts are already negotiated: each dataset comes with
a data plane endpoint and an access token (`Authorization: <token>`). The
three Cluj-Napoca feeds are live, so:

- `<feed>` is the current snapshot (reused for LIVE_TTL_S seconds),
- `<feed>@history` is every snapshot this agent has recorded, with a
  `snapshot_at` column, so the time-series ML (trends, daily patterns,
  anomalies over time) and the forecasting models have something to learn
  from. A background poller records a snapshot every POLL_INTERVAL_S seconds.

The vehicle feed is too big to keep whole, so `vehicles@history` holds a
per-area traffic summary instead (app/ml/traffic.py).
"""
from __future__ import annotations

import json
import logging
import tempfile
import threading
from dataclasses import dataclass
from typing import Callable
from datetime import datetime, timezone
from pathlib import Path

import httpx

from app.analysis.domain import BY_KEY, SNAPSHOT_COL
from app.config import Settings
from app.connector.edc_client import ConnectorError
from app.ml import traffic
from app.models import DatasetInfo
from app.sources.base import RawData

log = logging.getLogger(__name__)
HISTORY = "@history"


@dataclass
class Feed:
    key: str          # also the domain key
    token: str
    history: bool     # record snapshots
    compact: Callable[[list, datetime], list] | None = None  # what to keep of each snapshot
    history_title: str | None = None


class EndpointSource:
    name = "endpoints"

    def __init__(self, settings: Settings, http: httpx.Client | None = None):
        self.s = settings
        self.http = http or httpx.Client(timeout=settings.endpoint_timeout_s)
        self.feeds = {
            k: Feed(k, tok, True, *extra)
            for k, tok, extra in (("vehicles", settings.vehicles_token,
                                   (traffic.summarize, "Public transport traffic by area (history)")),
                                  ("bikes", settings.bikes_token, ()),
                                  ("parking", settings.parking_token, ()))
            if tok
        }
        self.dir = self._history_dir(settings.cache_dir / "history")
        self._locks = {k: threading.Lock() for k in self.feeds}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @staticmethod
    def _history_dir(p: Path) -> Path:
        try:
            p.mkdir(parents=True, exist_ok=True)
            return p
        except PermissionError:  # hostPath volumes are root-owned; we run as non-root
            alt = Path(tempfile.gettempdir()) / "ds2insight-history"
            alt.mkdir(parents=True, exist_ok=True)
            log.warning("%s not writable, keeping history in %s (lost on restart)", p, alt)
            return alt

    # ------------------------------------------------------------------ listing

    def history(self, key: str) -> list[dict]:
        """Recorded snapshots of a feed, oldest first: [{"t": iso, "data": [...]}]."""
        return self._snapshots(key) if key in self.feeds and self.feeds[key].history else []

    def _snapshots(self, key: str) -> list[dict]:
        f = self.dir / f"{key}.jsonl"
        if not f.exists():
            return []
        out = []
        for line in f.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:  # a line cut short by a crash
                continue
        return out

    def list_datasets(self) -> list[DatasetInfo]:
        out = []
        for f in self.feeds.values():
            d = BY_KEY[f.key]
            out.append(DatasetInfo(id=f.key, title=d.title, source=self.name, description=d.description,
                                   media_type="application/json",
                                   extra={"endpoint": self.s.dataplane_url, "live": True}))
            if f.history:
                snaps = self._snapshots(f.key)
                span = (f"{len(snaps)} snapshots since {snaps[0]['t'][:16].replace('T', ' ')} UTC"
                        if snaps else "no snapshots recorded yet")
                out.append(DatasetInfo(
                    id=f.key + HISTORY, title=f.history_title or d.title.replace("(live)", "(history)"), source=self.name,
                    description="Snapshots of the live feed recorded by this agent "
                                + (f"every {self.s.poll_interval_s / 60:g} min" if self.s.poll_interval_s > 0
                                   else "each time the live feed is read")
                                + f", for trends and daily patterns ({span}).",
                    media_type="application/json", extra={"snapshots": len(snaps), "live": False}))
        return out

    def max_age(self, dataset_id: str) -> float | None:
        if dataset_id.endswith(HISTORY):
            return max(self.s.poll_interval_s, self.s.live_ttl_s) or self.s.live_ttl_s
        return self.s.live_ttl_s

    # ------------------------------------------------------------------ fetching

    def _get(self, feed: Feed) -> tuple[bytes, str]:
        try:
            r = self.http.get(self.s.dataplane_url, headers={"Authorization": feed.token})
        except httpx.HTTPError as e:
            raise ConnectorError(f"data plane unreachable for {feed.key}: {e}") from e
        if r.status_code in (401, 403):
            raise ConnectorError(f"data plane refused the {feed.key} token (HTTP {r.status_code}); "
                                 "it may have expired, ask the organisers for a new one")
        if r.status_code >= 400:
            raise ConnectorError(f"data plane returned HTTP {r.status_code} for {feed.key}")
        return r.content, r.headers.get("content-type", "application/json")

    def _record(self, feed: Feed, content: bytes) -> None:
        if not feed.history:
            return
        try:
            data = json.loads(content)
        except ValueError:
            return
        now = datetime.now(timezone.utc)
        if feed.compact:
            data = feed.compact(data if isinstance(data, list) else [data], now)
        line = json.dumps({"t": now.isoformat(timespec="seconds"), "data": data},
                          separators=(",", ":"))
        f = self.dir / f"{feed.key}.jsonl"
        with self._locks[feed.key]:
            with f.open("a") as fh:
                fh.write(line + "\n")
            lines = f.read_text().splitlines()
            if len(lines) > self.s.history_max_snapshots * 1.1:  # trim now and then, not on every write
                tmp = f.with_suffix(".tmp")
                tmp.write_text("\n".join(lines[-self.s.history_max_snapshots:]) + "\n")
                tmp.replace(f)

    def snapshot(self, key: str) -> RawData:
        feed = self.feeds[key]
        content, media_type = self._get(feed)
        self._record(feed, content)
        return RawData(content, media_type, f"{key}.json")

    def fetch(self, dataset_id: str) -> RawData:
        key = dataset_id.removesuffix(HISTORY)
        if key not in self.feeds or (dataset_id.endswith(HISTORY) and not self.feeds[key].history):
            raise KeyError(dataset_id)
        if not dataset_id.endswith(HISTORY):
            return self.snapshot(key)

        snaps = self._snapshots(key)
        if not snaps:
            self.snapshot(key)
            snaps = self._snapshots(key)
        records = []
        for s in snaps:
            rows = s["data"] if isinstance(s["data"], list) else [s["data"]]
            records.extend({SNAPSHOT_COL: s["t"], **r} for r in rows if isinstance(r, dict))
        return RawData(json.dumps(records).encode(), "application/json", f"{key}_history.json")

    # ------------------------------------------------------------------ poller

    def start(self) -> None:
        if self.s.poll_interval_s <= 0 or not any(f.history for f in self.feeds.values()) or self._thread:
            return
        self._thread = threading.Thread(target=self._poll, name="snapshot-poller", daemon=True)
        self._thread.start()
        log.info("recording snapshots every %ss to %s", self.s.poll_interval_s, self.dir)

    def stop(self) -> None:
        self._stop.set()

    def _poll(self) -> None:
        while not self._stop.is_set():
            for f in self.feeds.values():
                if f.history:
                    try:
                        self.snapshot(f.key)
                    except Exception as e:  # keep polling; the next round may work
                        log.warning("snapshot of %s failed: %s", f.key, e)
            self._stop.wait(self.s.poll_interval_s)
