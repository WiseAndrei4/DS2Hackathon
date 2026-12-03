"""API and report schemas."""
from typing import Any, Literal

from pydantic import BaseModel, Field

Persona = Literal["general", "commuter", "city_officer", "data_engineer"]


class DatasetInfo(BaseModel):
    id: str
    title: str
    source: str  # "local" | "connector"
    description: str | None = None
    media_type: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class ColumnProfile(BaseModel):
    name: str
    label: str  # human-friendly name
    dtype: str
    semantic_type: str  # timestamp | numeric | categorical | identifier | geo_lat | geo_lon | text | boolean
    unit: str | None = None
    missing_pct: float
    unique: int
    stats: dict[str, Any] = Field(default_factory=dict)
    examples: list[Any] = Field(default_factory=list)


class QualityIssue(BaseModel):
    severity: Literal["info", "warning", "critical"]
    check: str
    column: str | None = None
    message: str
    affected_rows: int = 0


class Insight(BaseModel):
    kind: str  # trend | correlation | anomaly | seasonality | segment | status | forecast | recommendation
    title: str
    detail: str
    columns: list[str] = Field(default_factory=list)
    score: float = 0.0  # relevance, used for ranking


class NormalizationStep(BaseModel):
    column: str
    action: str
    detail: str


class Report(BaseModel):
    dataset: DatasetInfo
    rows: int
    columns: int
    profile: list[ColumnProfile]
    quality_score: float  # 0..100
    quality_issues: list[QualityIssue]
    normalization: list[NormalizationStep]
    insights: list[Insight]
    anomalies: list[dict[str, Any]]
    summary: str
    preview: list[dict[str, Any]]


class AnalyzeRequest(BaseModel):
    persona: Persona = "general"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    persona: Persona = "general"


class ExplainRequest(BaseModel):
    topic: str
    persona: Persona = "general"


class AskResponse(BaseModel):
    answer: str
    source: Literal["ml", "rules"]  # ml: intent classifier + models; rules: fallback help text
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    charts: list[dict[str, Any]] = Field(default_factory=list)  # see app/explain/charts.py
    # grouped explanations: one entry per part, {"id", "title", "text", "charts"}, in reading order
    sections: list[dict[str, Any]] = Field(default_factory=list)


# --------------------------------------------------------------------------- forecasting & planning

class ModelCard(BaseModel):
    """What a model is, how it was checked and how far to trust it."""
    name: str
    method: str  # xgboost | persistence | heuristic
    horizon_min: int | None = None
    train_rows: int = 0
    test_rows: int = 0
    mae: float | None = None           # typical error of what is used
    baseline_mae: float | None = None  # error of "no change"
    skill: float | None = None         # 1 - model error / baseline error
    cv_rank_corr: float | None = None  # site model: predicted vs measured use, on unseen stations
    unit: str = ""
    top_features: list[str] = Field(default_factory=list)
    note: str = ""
    trained_at: str | None = None      # when scripts/train.py saved it; None = no trained model



class Prediction(BaseModel):
    id: str
    name: str
    latitude: float | None = None
    longitude: float | None = None
    now: float | None = None
    capacity: float | None = None
    forecast: dict[str, float] = Field(default_factory=dict)  # "+15" -> value
    flag: str | None = None


class Forecast(BaseModel):
    feed: str
    target: str
    unit: str
    at: str | None = None
    history_snapshots: int = 0
    history_hours: float = 0.0
    models: list[ModelCard] = Field(default_factory=list)
    predictions: list[Prediction] = Field(default_factory=list)
    insights: list[Insight] = Field(default_factory=list)


class Recommendation(BaseModel):
    kind: str  # new_bike_station | bus_or_bike_lane | mobility_hub | transit_gap | rebalance
    title: str
    detail: str
    latitude: float | None = None
    longitude: float | None = None
    map_url: str | None = None
    score: float = 0.0
    evidence: dict[str, Any] = Field(default_factory=dict)


class Plan(BaseModel):
    generated_at: str
    site_model: ModelCard | None = None
    recommendations: list[Recommendation] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    map: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
