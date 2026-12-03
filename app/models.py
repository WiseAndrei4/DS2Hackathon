"""API and report schemas."""
from typing import Any, Literal

from pydantic import BaseModel, Field

Persona = Literal["general", "farmer", "city_officer", "data_engineer"]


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
    kind: str  # trend | correlation | anomaly | distribution | seasonality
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
    summary_source: Literal["llm", "rules"]
    preview: list[dict[str, Any]]


class AnalyzeRequest(BaseModel):
    persona: Persona = "general"
    use_llm: bool = True


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    persona: Persona = "general"


class AskResponse(BaseModel):
    answer: str
    source: Literal["llm", "rules"]
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
