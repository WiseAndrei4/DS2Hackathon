import json

import numpy as np
import pandas as pd

from app.analysis import insights, normalize, profiler, quality
from app.explain.agent import run_tool
from app.ingest import to_dataframe
from app.sources.base import RawData


def test_ingest_formats():
    csv = RawData(b"a;b\n1,5;x\n2,5;y\n", "text/csv")
    assert list(to_dataframe(csv).columns) == ["a", "b"]
    nested = RawData(json.dumps({"meta": {}, "data": {"items": [{"x": 1}, {"x": 2}, {"x": 3}]}}).encode(), "application/json")
    assert len(to_dataframe(nested)) == 3
    geo = {"type": "FeatureCollection", "features": [
        {"properties": {"name": "p"}, "geometry": {"type": "Point", "coordinates": [14.5, 46.0]}}]}
    gdf = to_dataframe(RawData(json.dumps(geo).encode(), "application/geo+json"))
    assert gdf.loc[0, "latitude"] == 46.0
    ld = to_dataframe(RawData(json.dumps({"@graph": [{"v": 1}]}).encode(), "application/ld+json"))
    assert len(ld) == 1


def test_normalize_repairs_messy_values():
    df = pd.DataFrame({
        "Date": ["13/04/2026", "14/04/2026", "15/04/2026"],
        "Temp_C": ["12,5", "N/A", "14,0"],
        "Energy (kWh)": ["1,234", "2,000", "3,500"],
        "City": ["Ljubljana", "ljubljana ", "Maribor"],
        "Irrigated": ["da", "nu", "da"],
    })
    out, units, steps = normalize.normalize(df)
    assert pd.api.types.is_datetime64_any_dtype(out["date"])
    assert out["date"].iloc[0] == pd.Timestamp("2026-04-13")
    assert out["temp"].iloc[0] == 12.5 and np.isnan(out["temp"].iloc[1])
    assert units["temp"] == "°C" and units["energy"] == "kWh"
    assert out["energy"].tolist() == [1234, 2000, 3500]
    assert out["city"].nunique() == 2
    assert out["irrigated"].tolist() == [True, False, True]
    assert steps


def test_iso_dates_are_not_day_swapped():
    df = pd.DataFrame({"observed_at": ["2026-01-12T00:00:00Z", "2026-01-13T00:00:00Z"], "v": [1, 2]})
    out, _, _ = normalize.normalize(df)
    assert out["observed_at"].iloc[0].month == 1


def _series(n=500):
    rng = np.random.default_rng(0)
    t = pd.date_range("2026-01-01", periods=n, freq="h")
    temp = 10 + 0.02 * np.arange(n) + 5 * np.sin(2 * np.pi * t.hour / 24) + rng.normal(0, .5, n)
    df = pd.DataFrame({"time": t, "temp": temp, "hum": 80 - temp + rng.normal(0, .5, n),
                       "site": rng.choice(["a", "b"], n)})
    df.loc[[50, 300], "temp"] = 70
    return df


def test_quality_and_insights():
    df = _series()
    prof = profiler.profile(df, {"temp": "°C"})
    types = {p.name: p.semantic_type for p in prof}
    assert types == {"time": "timestamp", "temp": "numeric", "hum": "numeric", "site": "categorical"}
    score, issues = quality.check(df, prof)
    assert any(i.check == "range" and i.column == "temp" for i in issues)
    ins, anomalies = insights.extract(df, prof, 0.01)
    kinds = {i.kind for i in ins}
    assert {"trend", "correlation", "anomaly"} <= kinds
    assert {50, 300} <= {a["_row"] for a in anomalies}


def test_agent_tools():
    df = _series()
    prof = profiler.profile(df, {})
    from app.models import DatasetInfo, Report
    rep = Report(dataset=DatasetInfo(id="x", title="x", source="local"), rows=len(df), columns=4, profile=prof,
                 quality_score=100, quality_issues=[], normalization=[], insights=[], anomalies=[{"_row": 1}],
                 summary="", summary_source="rules", preview=[])
    r = run_tool("aggregate", {"column": "temp", "agg": "max", "group_by": "site", "time_bucket": None, "filters": []}, df, rep)
    assert set(r["result"]) == {"a", "b"}
    r = run_tool("aggregate", {"column": "temp", "agg": "mean", "group_by": None, "time_bucket": "day",
                               "filters": [{"column": "site", "op": "==", "value": "a"}]}, df, rep)
    assert len(r["result"]) >= 20
    r = run_tool("get_rows", {"filters": [{"column": "temp", "op": ">", "value": 60}], "sort_by": "temp",
                              "descending": True, "limit": 5}, df, rep)
    assert r["matched"] == 2
    assert run_tool("get_anomalies", {"limit": 3}, df, rep) == [{"_row": 1}]
