"""HTTP API + web UI for the DS2 Insight Agent."""
from __future__ import annotations

import io
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse

from app.config import get_settings
from app.connector.edc_client import ConnectorError
from app.explain.qa import QA
from app.explain.topics import Explainer
from app.ml.engine import CLUJ_FEEDS, FEEDS, MobilityML
from app.models import AnalyzeRequest, AskRequest, AskResponse, ExplainRequest, DatasetInfo, Forecast, Plan, Report
from app.pipeline import Pipeline
from app.sources.connector_source import ConnectorSource
from app.sources.endpoint_source import EndpointSource
from app.sources.local_source import LocalSource

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
settings = get_settings()

if settings.data_source == "connector":
    source = ConnectorSource(settings)
elif settings.data_source == "endpoints":
    source = EndpointSource(settings)
else:
    source = LocalSource(settings.samples_dir)
pipeline = Pipeline(settings, source)
ml = MobilityML(settings, source, pipeline)
pipeline.extra_insights = ml.insights_for
qa = QA(pipeline, ml)
explainer = Explainer(qa)


@asynccontextmanager
async def lifespan(_app):
    if isinstance(source, EndpointSource):
        source.start()  # record snapshots of the live feeds for the history datasets
    yield
    if isinstance(source, EndpointSource):
        source.stop()


app = FastAPI(title="DS2 Insight Agent", version="0.3.0", lifespan=lifespan,
              description="Turns the Cluj-Napoca (RO) and Murska Sobota (SI) pilot datasets into forecasts, planning recommendations and "
                          "explanations people understand. All models run in this container.")
STATIC = Path(__file__).parent / "static"


def _handle(fn):
    try:
        return fn()
    except KeyError as e:
        raise HTTPException(404, f"unknown dataset {e}") from e
    except FileNotFoundError as e:
        raise HTTPException(404, f"unknown dataset {e}") from e
    except ConnectorError as e:
        raise HTTPException(502, f"connector: {e}") from e


@app.get("/", include_in_schema=False)
def ui():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "data_source": source.name, "ml_feeds": ml.feeds}


@app.get("/api/datasets", response_model=list[DatasetInfo])
def datasets():
    return _handle(source.list_datasets)


@app.post("/api/datasets/{dataset_id}/analyze", response_model=Report)
def analyze(dataset_id: str, req: AnalyzeRequest | None = None):
    req = req or AnalyzeRequest()
    return _handle(lambda: pipeline.analyze(dataset_id, req.persona))


@app.post("/api/datasets/{dataset_id}/ask", response_model=AskResponse)
def ask(dataset_id: str, req: AskRequest):
    """Answered locally: an intent classifier picks the computation, the data and models give the numbers."""
    return _handle(lambda: qa.answer(req.question, dataset_id, pipeline.analyze(dataset_id, req.persona)))


@app.get("/api/datasets/{dataset_id}/topics")
def topics(dataset_id: str):
    """The explanations available for this dataset (the buttons in the UI)."""
    return explainer.topics(dataset_id)


@app.post("/api/datasets/{dataset_id}/explain", response_model=AskResponse)
def explain(dataset_id: str, req: ExplainRequest):
    """A fixed, thorough explanation of one side of the data, computed from the data and models."""
    return _handle(lambda: explainer.explain(req.topic, dataset_id, pipeline.analyze(dataset_id, req.persona)))


@app.get("/api/forecast/{feed}", response_model=Forecast)
def forecast(feed: str):
    """XGBoost forecasts. Cluj-Napoca, 15/30/60 min ahead: bikes per station, free spaces per car park,
    public transport speed per area. Murska Sobota, 1/3/6 h ahead: vehicles per hour per traffic counter
    (si_traffic), PM10 per air station (si_air). Each horizon has a model card with its measured error."""
    if feed not in FEEDS:
        raise HTTPException(404, f"unknown feed {feed!r}; one of {list(FEEDS)}")
    return _handle(lambda: ml.forecast(feed))


@app.get("/api/plan", response_model=Plan)
def plan(region: str = "cluj"):
    """What the city could build or change. cluj: new bike stations, bus/bike lanes, mobility hubs, stations to
    rebalance. murska_sobota: bike stations for settlements without one, rush-hour and clean-air measures."""
    if region == "murska_sobota":
        if not any(k.startswith("si_") for k in getattr(source, "feeds", {})):
            raise HTTPException(400, "planning needs the Murska Sobota feeds (SI_*_TOKEN)")
        return _handle(ml.plan_si)
    if not any(f in ml.feeds for f in CLUJ_FEEDS):
        raise HTTPException(400, "planning needs DATA_SOURCE=endpoints with the Cluj feeds")
    return _handle(ml.plan)


@app.get("/api/ml/status")
def ml_status():
    """History recorded per feed and which horizons have a trained model."""
    return ml.status()


@app.post("/api/ml/train")
def ml_train(feeds: str | None = None, sites: bool = True, mode: str = "continue"):
    """Fit the models and save them to MODEL_DIR. Same as `python scripts/train.py`, for a deployed
    agent. Runs only when called. mode: continue (saved models learn the newer history), full
    (from scratch) or keep (nothing is fitted; returns the saved models' status)."""
    if mode not in ("continue", "full", "keep"):
        raise HTTPException(400, "mode must be continue, full or keep")
    if mode == "keep":
        return ml.status()
    if not ml.feeds:
        raise HTTPException(400, "training needs DATA_SOURCE=endpoints with the Cluj or Murska Sobota feeds")
    out: dict = {}
    for feed in (feeds.split(",") if feeds else ml.feeds):
        if feed not in FEEDS:
            raise HTTPException(404, f"unknown feed {feed!r}; one of {list(FEEDS)}")
        try:
            out[feed] = {h: {"method": m.method, "mae": m.mae, "baseline_mae": m.baseline_mae, "skill": m.skill,
                             "note": m.note} for h, m in ml.train_forecast(feed, mode=mode).items()}
        except (KeyError, ValueError, ConnectorError) as e:
            out[feed] = {"error": str(e)}
    if ml.available("si_traffic") and ml.available("si_air") and (not feeds or "si_air" in feeds):
        try:
            out["si_traffic_air_link"] = ml.train_si_link()
        except (KeyError, ValueError, ConnectorError) as e:
            out["si_traffic_air_link"] = {"error": str(e)}
    if sites and ml.available("bikes"):
        try:
            card = ml.train_site()
            out["bike_sites"] = {"method": card.method, "cv_rank_corr": card.cv_rank_corr, "note": card.note}
        except (KeyError, ValueError, ConnectorError) as e:
            out["bike_sites"] = {"error": str(e)}
    return out


@app.get("/api/datasets/{dataset_id}/normalized.csv")
def normalized_csv(dataset_id: str):
    """The cleaned dataset, so it can be reused downstream (data normalization theme)."""
    df = _handle(lambda: pipeline.frame(dataset_id))
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="{Path(dataset_id).stem}_normalized.csv"'})


@app.post("/api/datasets/{dataset_id}/refresh")
def refresh(dataset_id: str):
    """Drop cached results; with the connector source, re-run the transfer next time."""
    pipeline.invalidate(dataset_id)
    if isinstance(source, ConnectorSource):
        _handle(lambda: source.fetch(dataset_id, refresh=True))
    return {"status": "refreshed"}


@app.get("/api/connector/agreements")
def agreements():
    """Debug view of the raw contract agreements on our connector."""
    if not isinstance(source, ConnectorSource):
        raise HTTPException(400, "DATA_SOURCE is not 'connector'")
    return _handle(source.client.list_agreements)
