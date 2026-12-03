"""Training modes (continue / full / keep) and the provider-history cache, without fitting.

XGBoost is never called here: the continue logic runs against a stand-in model
whose "training" only records what it was given.
"""
from datetime import datetime, timedelta, timezone

import httpx
import numpy as np
import pandas as pd
import pytest

from app.config import Settings
from app.ml import forecast as fc
from app.sources.endpoint_source import EndpointSource

NOW = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)


# --------------------------------------------------------------------------- provider history cache

def _source(tmp_path, rows, seen):
    def handler(req):
        page, size = int(req.url.params["page"]), int(req.url.params["pageSize"])
        seen.append(page)
        return httpx.Response(200, json={"page": page, "pageSize": size, "total": len(rows),
                                         "items": rows[(page - 1) * size: page * size]})

    s = Settings(_env_file=None, data_source="endpoints", si_traffic_token="t", si_page_size=10,
                 cache_dir=tmp_path, poll_interval_s=0)
    return EndpointSource(s, http=httpx.Client(transport=httpx.MockTransport(handler)))


def _rows(hours, start=0):  # newest first, like order=desc
    return [{"time": (NOW - timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%SZ"), "entity_id": 1, "count": float(h)}
            for h in range(start, start + hours)]


def test_history_is_cached_and_only_new_hours_are_downloaded(tmp_path):
    import json

    seen = []
    history = _rows(50, start=3)  # the provider's history up to 3 h ago
    src = _source(tmp_path, history, seen)
    raw = src.fetch_deep("si_traffic", pages=5)
    assert len(json.loads(raw.content)) == 50 and seen == [1, 2, 3, 4, 5]
    assert (tmp_path / "history" / "si_traffic.provider.json").exists()

    seen.clear()
    history[:0] = _rows(3)  # three newer hours published since
    raw = src.fetch_deep("si_traffic", pages=5)
    rows = json.loads(raw.content)
    assert seen == [1]  # the first page already reaches the cached hours
    assert src.last_deep["new"] == 3 and len(rows) == 50  # trimmed to pages * page size, newest kept
    assert rows[-1]["time"] == NOW.strftime("%Y-%m-%dT%H:%M:%SZ")  # oldest first, newest last


# --------------------------------------------------------------------------- continue

class FakeModel:
    """Stands in for a fitted XGBRegressor: predicts no change, records further training."""

    def __init__(self, trained_on=0):
        self.trained_on = trained_on

    def predict(self, X):
        return np.zeros(len(X))

    def get_booster(self):
        return type("B", (), {"get_score": lambda self, importance_type=None: {"now": 1.0}})()


@pytest.fixture
def no_xgboost(monkeypatch):
    calls = []

    def fake_continue(model, X, y, n_trees):
        calls.append(len(X))
        return FakeModel(model.trained_on + len(X))

    monkeypatch.setattr(fc, "_continue", fake_continue)
    monkeypatch.setattr(fc, "_new_model", lambda *a, **k: pytest.fail("continue must not fit from scratch"))
    return calls


SPEC = fc.Spec(feed="si_traffic", entity="counter_id", y="vehicles", label="vehicles", unit="vehicles/h",
               horizons=(60, 180), lags=(60, 180))


def _panel(hours):
    t = pd.date_range(end=pd.Timestamp(NOW), periods=hours, freq="h", tz="UTC")
    return pd.DataFrame({"snapshot_at": np.repeat(t, 2), "counter_id": ["a", "b"] * hours,
                         "vehicles": np.tile([10.0, 20.0], hours) + np.repeat(np.arange(hours) % 24, 2)})


def test_continue_keeps_the_model_when_nothing_is_new(no_xgboost):
    panel = _panel(100)
    base = fc.HorizonModel(horizon=60, method="xgboost", model=FakeModel(500), mae=1.0, train_rows=500)
    out = fc.continue_all(panel, SPEC, {60: base, 180: base}, ["a", "b"], since=panel["snapshot_at"].max())
    assert no_xgboost == []
    assert out[60].model.trained_on == 500 and "kept as it was" in out[60].note


def test_continue_trains_on_the_new_rows_only(no_xgboost):
    panel = _panel(200)
    since = panel["snapshot_at"].max() - pd.Timedelta(hours=60)
    saved = {h: fc.HorizonModel(horizon=h, method="xgboost", model=FakeModel(1000), mae=2.0, train_rows=1000)
             for h in (60, 180)}
    out = fc.continue_all(panel, SPEC, saved, ["a", "b"], since=since)
    m = out[60]
    assert m.method == "xgboost" and m.model.trained_on > 1000
    new_examples = 2 * (60 - 1)  # 2 counters, hours after `since` with a value 1 h later
    assert m.model.trained_on - 1000 == new_examples  # measured part + the rest, never the old rows again
    assert m.train_rows == 1000 + new_examples and m.test_rows > 0 and m.baseline_mae is not None
    assert "continued with" in m.note


def test_continue_without_a_saved_model_falls_back_to_full(monkeypatch):
    called = []
    monkeypatch.setattr(fc, "train_horizon", lambda *a, **k: called.append(a[3]) or fc.HorizonModel(horizon=a[3], method="persistence"))
    panel = _panel(50)
    fc.continue_all(panel, SPEC, {}, ["a", "b"], since=panel["snapshot_at"].min())
    assert called == [60, 180]


def test_engine_rejects_unknown_mode(tmp_path):
    from app.ml.engine import MobilityML
    from app.pipeline import Pipeline

    s = Settings(_env_file=None, data_source="endpoints", parking_token="p", cache_dir=tmp_path,
                 model_dir=tmp_path / "m", poll_interval_s=0)
    src = EndpointSource(s)
    with pytest.raises(ValueError, match="mode"):
        MobilityML(s, src, Pipeline(s, src)).train_forecast("parking", mode="partial")
