"""Turns an analysis Report into a plain-language explanation.

Uses Claude when an API key is configured; otherwise falls back to a
deterministic, template-based summary so the agent always works offline.
"""
from __future__ import annotations

import json
import logging

from app.config import Settings
from app.explain.personas import PERSONAS, SYSTEM_BASE
from app.models import Report

log = logging.getLogger(__name__)

FALLBACK_BETA = "server-side-fallback-2026-07-01"


def get_client(settings: Settings):
    if not settings.llm_enabled or not settings.anthropic_api_key:
        return None
    import anthropic

    return anthropic.Anthropic(api_key=settings.anthropic_api_key)


def compact_report(r: Report) -> dict:
    """What the model sees: the analysis, not the raw data."""
    return {
        "dataset": r.dataset.model_dump(include={"title", "description", "source", "extra"}),
        "rows": r.rows,
        "columns": [
            {k: v for k, v in p.model_dump().items() if k in ("name", "label", "semantic_type", "unit", "missing_pct", "unique", "stats", "examples")}
            for p in r.profile
        ],
        "quality_score": r.quality_score,
        "quality_issues": [i.model_dump() for i in r.quality_issues[:15]],
        "normalization": [s.model_dump() for s in r.normalization[:20]],
        "insights": [i.model_dump() for i in r.insights[:12]],
        "anomaly_examples": r.anomalies[:5],
    }


def text_of(response) -> str:
    return "\n".join(b.text for b in response.content if getattr(b, "type", None) == "text").strip()


def llm_summary(client, settings: Settings, report: Report, persona: str) -> str | None:
    import anthropic

    try:
        response = client.beta.messages.create(
            model=settings.llm_model,
            max_tokens=4000,
            betas=[FALLBACK_BETA],
            fallbacks="default",
            output_config={"effort": settings.llm_effort},
            system=SYSTEM_BASE.format(audience=PERSONAS.get(persona, PERSONAS["general"])),
            messages=[{
                "role": "user",
                "content": "Here is the analysis of the dataset. Explain it.\n\n<analysis>\n"
                           + json.dumps(compact_report(report), default=str, ensure_ascii=False)
                           + "\n</analysis>",
            }],
        )
    except anthropic.APIConnectionError as e:
        log.warning("LLM unreachable: %s", e)
        return None
    except anthropic.RateLimitError:
        log.warning("LLM rate limited")
        return None
    except anthropic.APIStatusError as e:
        log.warning("LLM error %s: %s", e.status_code, e.message)
        return None
    if response.stop_reason == "refusal":
        log.warning("LLM declined to summarise")
        return None
    return text_of(response) or None


def rule_summary(r: Report, persona: str = "general") -> str:
    lines = []
    ts = [p for p in r.profile if p.semantic_type == "timestamp"]
    period = ""
    if ts and ts[0].stats.get("min"):
        period = f", covering {str(ts[0].stats['min'])[:10]} to {str(ts[0].stats['max'])[:10]}"
    measures = [p.label + (f" ({p.unit})" if p.unit else "") for p in r.profile if p.semantic_type == "numeric"][:6]
    lines.append(f"**{r.dataset.title}** has {r.rows:,} records and {r.columns} fields{period}.")
    if measures:
        lines.append("It measures: " + ", ".join(measures) + ".")
    grade = "good" if r.quality_score >= 80 else "fair" if r.quality_score >= 60 else "poor"
    lines.append(f"\nData quality is **{grade}** ({r.quality_score:.0f}/100).")
    for i in [i for i in r.quality_issues if i.severity != "info"][:3]:
        lines.append(f"- {i.message}")
    if r.insights:
        lines.append("\n**Key findings**")
        for i in r.insights[:5]:
            lines.append(f"- **{i.title}.** {i.detail}")
    if r.normalization:
        lines.append(f"\nThe agent cleaned the data in {len(r.normalization)} steps (see Normalization).")
    lines.append("\n_Automatic summary. Set ANTHROPIC_API_KEY for an AI-written explanation._")
    return "\n".join(lines)


def summarize(settings: Settings, report: Report, persona: str, use_llm: bool = True) -> tuple[str, str]:
    client = get_client(settings) if use_llm else None
    if client:
        text = llm_summary(client, settings, report, persona)
        if text:
            return text, "llm"
    return rule_summary(report, persona), "rules"
