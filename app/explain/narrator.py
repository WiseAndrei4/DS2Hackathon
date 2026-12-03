"""Turns an analysis Report into a plain-language explanation.

Deterministic and local: the summary is built from the computed findings,
ordered by what the chosen persona cares about.
"""
from __future__ import annotations

from app.explain.personas import PRIORITIES
from app.models import Report


def rule_summary(r: Report, persona: str = "general") -> str:
    lines = []
    ts = [p for p in r.profile if p.semantic_type == "timestamp"]
    period = ""
    if ts and ts[0].stats.get("min") and not r.dataset.extra.get("live_snapshot"):
        period = f", covering {str(ts[0].stats['min'])[:16]} to {str(ts[0].stats['max'])[:16]}"
    if persona == "data_engineer":
        lines.append(f"**{r.dataset.title}**: {r.rows:,} records, {r.columns} fields{period}.")
        measures = [p.label + (f" ({p.unit})" if p.unit else "") for p in r.profile if p.semantic_type == "numeric"][:8]
        if measures:
            lines.append("It measures: " + ", ".join(measures) + ".")
    prio = PRIORITIES.get(persona, PRIORITIES["general"])
    ranked = sorted(r.insights, key=lambda i: (-prio.get(i.kind, 0.5) * i.score))
    if ranked:
        if persona == "data_engineer":
            lines.append("\n**Key findings**")
        for i in ranked[:6]:
            lines.append(f"- **{i.title}.** {i.detail}")
    grade = "good" if r.quality_score >= 80 else "fair" if r.quality_score >= 60 else "poor"
    issues = [i for i in r.quality_issues if i.severity != "info"][:3]
    lines.append(f"\nData quality: **{grade}** ({r.quality_score:.0f}/100)" + (":" if issues else "."))
    for i in issues:
        lines.append(f"- {i.message}")
    if persona == "data_engineer" and r.normalization:
        lines.append(f"\nThe agent cleaned the data in {len(r.normalization)} steps (see “What the agent cleaned before analysing”).")
    return "\n".join(lines)


def summarize(report: Report, persona: str = "general") -> str:
    return rule_summary(report, persona)
