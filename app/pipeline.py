"""End-to-end: fetch -> parse -> normalize -> profile -> quality -> ML insights -> explain."""
from __future__ import annotations

import logging
import threading

import pandas as pd

from app.analysis import insights, normalize, profiler, quality
from app.analysis.profiler import _jsonable
from app.config import Settings
from app.explain import narrator
from app.ingest import to_dataframe
from app.models import DatasetInfo, Report
from app.sources.base import DataSource

log = logging.getLogger(__name__)


class Pipeline:
    def __init__(self, settings: Settings, source: DataSource):
        self.s = settings
        self.source = source
        self._frames: dict[str, pd.DataFrame] = {}
        self._reports: dict[tuple[str, str, bool], Report] = {}
        self._lock = threading.Lock()

    def dataset_info(self, dataset_id: str) -> DatasetInfo:
        for d in self.source.list_datasets():
            if d.id == dataset_id:
                return d
        raise KeyError(dataset_id)

    def frame(self, dataset_id: str) -> pd.DataFrame:
        with self._lock:
            if dataset_id in self._frames:
                return self._frames[dataset_id]
        raw = self.source.fetch(dataset_id)
        df = to_dataframe(raw, self.s.max_rows)
        df, units, steps = normalize.normalize(df)
        df.attrs["units"] = units
        df.attrs["normalization"] = steps
        with self._lock:
            self._frames[dataset_id] = df
        return df

    def analyze(self, dataset_id: str, persona: str = "general", use_llm: bool = True) -> Report:
        key = (dataset_id, persona, use_llm)
        with self._lock:
            if key in self._reports:
                return self._reports[key]
        info = self.dataset_info(dataset_id)
        df = self.frame(dataset_id)
        prof = profiler.profile(df, df.attrs["units"])
        score, issues = quality.check(df, prof)
        ins, anomalies = insights.extract(df, prof, self.s.anomaly_contamination)
        preview = [{k: _jsonable(v) for k, v in r.items()} for r in df.head(20).to_dict("records")]
        report = Report(
            dataset=info, rows=len(df), columns=df.shape[1], profile=prof,
            quality_score=score, quality_issues=issues,
            normalization=df.attrs["normalization"], insights=ins, anomalies=anomalies,
            summary="", summary_source="rules", preview=preview,
        )
        report.summary, report.summary_source = narrator.summarize(self.s, report, persona, use_llm)
        with self._lock:
            self._reports[key] = report
        return report

    def invalidate(self, dataset_id: str) -> None:
        with self._lock:
            self._frames.pop(dataset_id, None)
            for k in [k for k in self._reports if k[0] == dataset_id]:
                self._reports.pop(k)
