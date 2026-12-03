"""End-to-end: fetch -> parse -> normalize -> profile -> quality -> ML insights -> explain."""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable

import pandas as pd

from app.analysis import domain, insights, normalize, profiler, quality
from app.analysis.profiler import _jsonable
from app.config import Settings
from app.explain import narrator
from app.ingest import to_dataframe
from app.models import DatasetInfo, Insight, Report
from app.sources.base import DataSource

log = logging.getLogger(__name__)


class Pipeline:
    def __init__(self, settings: Settings, source: DataSource):
        self.s = settings
        self.source = source
        self._frames: dict[str, tuple[float, pd.DataFrame]] = {}
        self._reports: dict[tuple[str, str], tuple[float, Report]] = {}
        self._lock = threading.Lock()
        # forecasts from app/ml, merged into the findings of the matching dataset
        self.extra_insights: Callable[[str], list[Insight]] | None = None

    def _fresh(self, dataset_id: str, created: float) -> bool:
        """Live feeds expire (source.max_age); files and agreements don't."""
        max_age = getattr(self.source, "max_age", lambda _id: None)(dataset_id)
        return max_age is None or time.time() - created < max_age

    def dataset_info(self, dataset_id: str) -> DatasetInfo:
        for d in self.source.list_datasets():
            if d.id == dataset_id:
                return d
        raise KeyError(dataset_id)

    def frame(self, dataset_id: str) -> pd.DataFrame:
        with self._lock:
            hit = self._frames.get(dataset_id)
            if hit and self._fresh(dataset_id, hit[0]):
                return hit[1]
        df = self.build(self.source.fetch(dataset_id))
        with self._lock:
            self._frames[dataset_id] = (time.time(), df)
        return df

    def build(self, raw) -> pd.DataFrame:
        """Parse, normalize and apply the matching domain to raw data (no caching)."""
        df = to_dataframe(raw, self.s.max_rows)
        dom = domain.detect(df.columns)
        df, units, steps = normalize.normalize(df)
        if dom:
            df = domain.apply(df, dom, units, steps)
        df.attrs["units"] = units
        df.attrs["normalization"] = steps
        return df

    def analyze(self, dataset_id: str, persona: str = "general") -> Report:
        key = (dataset_id, persona)
        with self._lock:
            hit = self._reports.get(key)
            if hit and self._fresh(dataset_id, hit[0]):
                return hit[1]
        info = self.dataset_info(dataset_id)
        df = self.frame(dataset_id)
        prof = profiler.profile(df, df.attrs["units"])
        for p in prof:
            p.semantic_type = df.attrs.get("roles", {}).get(p.name, p.semantic_type)
        dom = domain.BY_KEY.get(df.attrs.get("domain"))
        score, issues = quality.check(df, prof, set(df.attrs.get("optional", ())), bool(df.attrs.get("snapshot")),
                                     set(df.attrs.get("explained_missing", ())))
        if dom and dom.checks:
            extra_issues = dom.checks(df)
            score = max(0.0, score - sum(quality.WEIGHT[i.severity] for i in extra_issues))
            issues = sorted(extra_issues + issues, key=lambda i: ("critical", "warning", "info").index(i.severity))
        extra = dom.insights(df) if dom and dom.insights else []
        if self.extra_insights:
            extra += self.extra_insights(dataset_id)
        ins, anomalies = insights.extract(df, prof, self.s.anomaly_contamination, extra)
        if dom:
            info = info.model_copy(update={
                "description": info.description or dom.description,
                "extra": {**info.extra, "domain": dom.key, "glossary": dom.glossary,
                          "live_snapshot": bool(df.attrs.get("snapshot"))}})
        preview = [{k: _jsonable(v) for k, v in r.items()} for r in df.head(20).to_dict("records")]
        report = Report(
            dataset=info, rows=len(df), columns=df.shape[1], profile=prof,
            quality_score=score, quality_issues=issues,
            normalization=df.attrs["normalization"], insights=ins, anomalies=anomalies,
            summary="", preview=preview,
        )
        report.summary = narrator.summarize(report, persona)
        with self._lock:
            self._reports[key] = (time.time(), report)
        return report

    def invalidate(self, dataset_id: str) -> None:
        with self._lock:
            self._frames.pop(dataset_id, None)
            for k in [k for k in self._reports if k[0] == dataset_id]:
                self._reports.pop(k)
