"""HTTP API + web UI for the DS2 Insight Agent."""
from __future__ import annotations

import io
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse

from app.config import get_settings
from app.connector.edc_client import ConnectorError
from app.explain import agent
from app.models import AnalyzeRequest, AskRequest, AskResponse, DatasetInfo, Report
from app.pipeline import Pipeline
from app.sources.connector_source import ConnectorSource
from app.sources.local_source import LocalSource

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
settings = get_settings()

source = ConnectorSource(settings) if settings.data_source == "connector" else LocalSource(settings.samples_dir)
pipeline = Pipeline(settings, source)

app = FastAPI(title="DS2 Insight Agent", version="0.1.0",
              description="Turns data pulled through a DS2 connector into explanations people understand.")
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
    return {"status": "ok", "data_source": source.name,
            "llm": bool(settings.anthropic_api_key and settings.llm_enabled), "model": settings.llm_model}


@app.get("/api/datasets", response_model=list[DatasetInfo])
def datasets():
    return _handle(source.list_datasets)


@app.post("/api/datasets/{dataset_id}/analyze", response_model=Report)
def analyze(dataset_id: str, req: AnalyzeRequest | None = None):
    req = req or AnalyzeRequest()
    return _handle(lambda: pipeline.analyze(dataset_id, req.persona, req.use_llm))


@app.post("/api/datasets/{dataset_id}/ask", response_model=AskResponse)
def ask(dataset_id: str, req: AskRequest):
    def run():
        report = pipeline.analyze(dataset_id, req.persona, use_llm=False)
        return agent.ask(settings, req.question, pipeline.frame(dataset_id), report, req.persona)
    return _handle(run)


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
