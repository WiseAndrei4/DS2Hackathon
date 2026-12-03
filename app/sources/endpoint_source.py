"""Reads the hackathon pilot datasets straight from the providers' data planes.

For the hackathon, contracts are already negotiated: each dataset comes with
a data plane endpoint and an access token (`Authorization: <token>`). Two
pilots are wired in, each a "region" the UI can switch between:

- Cluj-Napoca, Romania: vehicles, bikes, parking (live); air quality (daily
  PM10 history)
- Murska Sobota, Slovenia: traffic counts, air quality, bike docking stations,
  streets, city districts, settlements, geo entities. Traffic and air quality
  are long hourly histories served in pages; the agent reads the newest pages.

The three Cluj-Napoca feeds are live, so:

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

def _ts(s) -> datetime:
    """An ISO time from the provider ('2026-12-03T13:00:27.185625Z') as an aware datetime."""
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return datetime.min.replace(tzinfo=timezone.utc)


REGIONS = {"cluj": "Cluj-Napoca, Romania", "murska_sobota": "Murska Sobota, Slovenia"}


@dataclass
class Feed:
    key: str          # also the domain key
    token: str
    history: bool     # record snapshots
    compact: Callable[[list, datetime], list] | None = None  # what to keep of each snapshot
    history_title: str | None = None
    url: str = ""
    region: str = "cluj"
    paged: bool = False           # {"page", "pageSize", "total", "items"} responses
    title: str | None = None      # for feeds without a domain
    description: str | None = None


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
        if settings.air_token:  # a daily history kept by the provider: nothing to record
            self.feeds["air"] = Feed("air", settings.air_token, False)
        for f in self.feeds.values():
            f.url = settings.dataplane_url
        si = (("si_traffic", settings.si_traffic_token, True, None, None),
              ("si_air", settings.si_air_token, True, None, None),
              ("si_bikes", settings.si_bikes_token, False, None, None),
              ("si_streets", settings.si_streets_token, False, None, None),
              ("si_districts", settings.si_districts_token, False, None, None),
              ("si_settlements", settings.si_settlements_token, False, None, None),
              ("si_geo", settings.si_geo_token, False, "Geo entities (Murska Sobota)",
               "Geographic entities of the Murska Sobota pilot (counters, stations, districts)."))
        for key, tok, paged, title, desc in si:
            if tok:
                self.feeds[key] = Feed(key, tok, False, url=settings.si_dataplane_url, region="murska_sobota",
                                       paged=paged, title=title, description=desc)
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
            d = BY_KEY.get(f.key)
            region = {"region": f.region, "region_name": REGIONS[f.region]}
            out.append(DatasetInfo(id=f.key, title=d.title if d else f.title or f.key, source=self.name,
                                   description=d.description if d else f.description,
                                   media_type="application/json",
                                   extra={"endpoint": f.url, "live": f.history, **region}))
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
                    media_type="application/json", extra={"snapshots": len(snaps), "live": False, **region}))
        return out

    def max_age(self, dataset_id: str) -> float | None:
        feed = self.feeds.get(dataset_id.removesuffix(HISTORY))
        if feed and not feed.history:  # hourly, daily or reference data: no need to re-read every minute
            return 900.0
        if dataset_id.endswith(HISTORY):
            return max(self.s.poll_interval_s, self.s.live_ttl_s) or self.s.live_ttl_s
        return self.s.live_ttl_s

    # ------------------------------------------------------------------ fetching

    def _get(self, feed: Feed) -> tuple[bytes, str]:
        if feed.paged:
            return self._get_pages(feed)
        r = self._request(feed)
        if r.content.strip() in (b"", b"null"):
            raise ConnectorError(f"the provider has not published any data for {feed.key} yet; try another dataset")
        return r.content, r.headers.get("content-type", "application/json")

    def _get_pages(self, feed: Feed, pages: int | None = None, until: str | None = None) -> tuple[bytes, str]:
        """Newest rows first, page by page, up to `pages` (default SI_MAX_PAGES) pages.
        `until`: stop after the page that reaches back to this time (rows already cached)."""
        items: list = []
        for page in range(1, max(1, pages or self.s.si_max_pages) + 1):
            r = self._request(feed, {"page": page, "pageSize": self.s.si_page_size, "order": "desc"})
            try:
                body = r.json()
            except ValueError as e:
                raise ConnectorError(f"data plane sent a page of {feed.key} that is not JSON") from e
            got = body.get("items") or [] if isinstance(body, dict) else []
            items.extend(got)
            if not got or len(items) >= int(body.get("total") or 0):
                break
            if until and min(_ts(r.get("time")) for r in got) <= _ts(until):
                break
        if not items:
            raise ConnectorError(f"the provider has not published any data for {feed.key} yet; try another dataset")
        items.reverse()  # oldest first, like the other feeds
        return json.dumps(items).encode(), "application/json"

    def _request(self, feed: Feed, params: dict | None = None) -> httpx.Response:
        try:
            r = self.http.get(feed.url or self.s.dataplane_url, headers={"Authorization": feed.token}, params=params)
        except httpx.HTTPError as e:
            raise ConnectorError(f"data plane unreachable for {feed.key}: {e}") from e
        if r.status_code in (401, 403):
            raise ConnectorError(f"data plane refused the {feed.key} token (HTTP {r.status_code}); "
                                 "it may have expired, ask the organisers for a new one")
        if r.status_code >= 400:
            raise ConnectorError(f"data plane returned HTTP {r.status_code} for {feed.key}")
        return r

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

    def fetch_deep(self, key: str, pages: int) -> RawData:
        """Up to `pages` pages of a paged feed's history, for training. The rows are kept in
        <CACHE_DIR>/history/<key>.provider.json, so the next call downloads only the hours
        since the newest cached one (the provider's history does not change)."""
        feed = self.feeds[key]
        if not feed.paged:
            return self.fetch(key)
        cache = self.dir / f"{key}.provider.json"
        try:
            old = json.loads(cache.read_text()) if cache.exists() else []
        except ValueError:  # cut short by a crash: download again
            old = []
        newest = max((r["time"] for r in old if r.get("time")), key=_ts, default=None)
        content, _ = self._get_pages(feed, pages, until=newest)
        new = json.loads(content)
        rows = {(r.get("time"), r.get("entity_id")): r for r in old}
        added = sum(1 for r in new if (r.get("time"), r.get("entity_id")) not in rows)
        rows.update({(r.get("time"), r.get("entity_id")): r for r in new})
        keep = sorted(rows.values(), key=lambda r: _ts(r.get("time")))[-pages * self.s.si_page_size:]
        tmp = cache.with_suffix(".tmp")
        tmp.write_text(json.dumps(keep, separators=(",", ":")))
        tmp.replace(cache)
        self.last_deep = {"key": key, "cached": len(old), "downloaded": len(new), "new": added, "rows": len(keep)}
        log.info("%s history: %s cached rows, %s downloaded, %s new", key, len(old), len(new), added)
        return RawData(json.dumps(keep).encode(), "application/json", f"{key}.json")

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
