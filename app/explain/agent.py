"""Question answering over one dataset.

Claude gets read-only tools that compute over the DataFrame inside this
container. Only tool results (aggregates, a few rows) leave the cluster, never
the whole dataset.
"""
from __future__ import annotations

import json
import logging
from typing import Any

import pandas as pd

from app.analysis.profiler import _jsonable
from app.config import Settings
from app.explain.narrator import FALLBACK_BETA, compact_report, get_client, text_of
from app.explain.personas import PERSONAS, SYSTEM_BASE
from app.models import AskResponse, Report

log = logging.getLogger(__name__)
MAX_TURNS = 8
OPS = ["==", "!=", ">", ">=", "<", "<=", "contains"]

TOOLS = [
    {
        "name": "aggregate",
        "description": "Compute an aggregate of a column, optionally grouped by another column or by a time bucket, "
                       "optionally after filtering rows. Use it for any number you put in the answer.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "column": {"type": "string", "description": "Column to aggregate (normalized name)."},
                "agg": {"type": "string", "enum": ["mean", "median", "min", "max", "sum", "count", "std", "nunique"]},
                "group_by": {"type": ["string", "null"], "description": "Column to group by, or null."},
                "time_bucket": {"type": ["string", "null"], "enum": ["hour", "day", "week", "month", "year", None],
                                "description": "Bucket the first timestamp column; null for none."},
                "filters": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "column": {"type": "string"},
                            "op": {"type": "string", "enum": OPS},
                            "value": {"type": ["string", "number", "boolean"]},
                        },
                        "required": ["column", "op", "value"],
                    },
                },
            },
            "required": ["column", "agg", "group_by", "time_bucket", "filters"],
        },
    },
    {
        "name": "get_rows",
        "description": "Return up to 20 rows matching filters, optionally sorted. Use to look at concrete examples.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "filters": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "column": {"type": "string"},
                            "op": {"type": "string", "enum": OPS},
                            "value": {"type": ["string", "number", "boolean"]},
                        },
                        "required": ["column", "op", "value"],
                    },
                },
                "sort_by": {"type": ["string", "null"]},
                "descending": {"type": "boolean"},
                "limit": {"type": "integer"},
            },
            "required": ["filters", "sort_by", "descending", "limit"],
        },
    },
    {
        "name": "get_anomalies",
        "description": "Return the records the anomaly detector flagged as most unusual, with the columns driving each.",
        "strict": True,
        "input_schema": {"type": "object", "additionalProperties": False,
                         "properties": {"limit": {"type": "integer"}}, "required": ["limit"]},
    },
]


class ToolError(ValueError):
    pass


def _apply_filters(df: pd.DataFrame, filters: list[dict]) -> pd.DataFrame:
    for f in filters or []:
        c, op, v = f["column"], f["op"], f["value"]
        if c not in df.columns:
            raise ToolError(f"unknown column {c!r}; columns are {list(df.columns)}")
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            v = pd.Timestamp(v)
            if s.dt.tz is not None and v.tzinfo is None:
                v = v.tz_localize(s.dt.tz)
        if op == "contains":
            m = s.astype(str).str.contains(str(v), case=False, na=False)
        else:
            m = {"==": s == v, "!=": s != v, ">": s > v, ">=": s >= v, "<": s < v, "<=": s <= v}[op]
        df = df[m]
    return df


def run_tool(name: str, args: dict[str, Any], df: pd.DataFrame, report: Report) -> Any:
    if name == "aggregate":
        col = args["column"]
        if col not in df.columns:
            raise ToolError(f"unknown column {col!r}; columns are {list(df.columns)}")
        d = _apply_filters(df, args.get("filters") or [])
        keys = []
        if args.get("group_by"):
            if args["group_by"] not in d.columns:
                raise ToolError(f"unknown column {args['group_by']!r}")
            keys.append(d[args["group_by"]])
        if args.get("time_bucket"):
            ts = [c for c in d.columns if pd.api.types.is_datetime64_any_dtype(d[c])]
            if not ts:
                raise ToolError("dataset has no timestamp column")
            freq = {"hour": "h", "day": "D", "week": "W", "month": "M", "year": "Y"}[args["time_bucket"]]
            keys.append(d[ts[0]].dt.to_period(freq).astype(str).rename(args["time_bucket"]))
        if keys:
            res = d.groupby(keys)[col].agg(args["agg"])
            res = res.head(60)
            return {"rows_used": len(d), "result": {str(k): _jsonable(v) for k, v in res.items()}}
        return {"rows_used": len(d), "result": _jsonable(d[col].agg(args["agg"]))}
    if name == "get_rows":
        d = _apply_filters(df, args.get("filters") or [])
        if args.get("sort_by"):
            d = d.sort_values(args["sort_by"], ascending=not args.get("descending", False))
        lim = max(1, min(int(args.get("limit") or 10), 20))
        return {"matched": len(d), "rows": [{k: _jsonable(v) for k, v in r.items()} for r in d.head(lim).to_dict("records")]}
    if name == "get_anomalies":
        lim = max(1, min(int(args.get("limit") or 10), 20))
        return report.anomalies[:lim]
    raise ToolError(f"unknown tool {name}")


def ask(settings: Settings, question: str, df: pd.DataFrame, report: Report, persona: str) -> AskResponse:
    client = get_client(settings)
    if client is None:
        return AskResponse(
            answer="Questions need the AI layer. Set ANTHROPIC_API_KEY to enable it. "
                   "Meanwhile, the summary and findings above are generated automatically.",
            source="rules",
        )
    import anthropic

    system = (
        SYSTEM_BASE.format(audience=PERSONAS.get(persona, PERSONAS["general"]))
        + "\n\nAnswer the user's question about this dataset. Use the tools to compute any number you state; "
          "don't estimate from the summary when a tool can give the exact value. If the data can't answer the "
          "question, say what is missing.\n\n<analysis>\n"
        + json.dumps(compact_report(report), default=str, ensure_ascii=False)
        + "\n</analysis>"
    )
    messages: list[dict] = [{"role": "user", "content": question}]
    calls: list[dict] = []

    for _ in range(MAX_TURNS):
        try:
            response = client.beta.messages.create(
                model=settings.llm_model,
                max_tokens=8000,
                betas=[FALLBACK_BETA],
                fallbacks="default",
                output_config={"effort": settings.llm_effort},
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                tools=TOOLS,
                messages=messages,
            )
        except anthropic.RateLimitError:
            return AskResponse(answer="The AI service is busy right now. Try again in a minute.", source="rules", tool_calls=calls)
        except anthropic.APIConnectionError:
            return AskResponse(answer="The AI service can't be reached from this node.", source="rules", tool_calls=calls)
        except anthropic.APIStatusError as e:
            log.warning("LLM error %s: %s", e.status_code, e.message)
            return AskResponse(answer=f"The AI service returned an error ({e.status_code}).", source="rules", tool_calls=calls)

        if response.stop_reason == "refusal":
            return AskResponse(answer="The AI declined to answer this question.", source="llm", tool_calls=calls)
        if response.stop_reason != "tool_use":
            return AskResponse(answer=text_of(response) or "(no answer)", source="llm", tool_calls=calls)

        messages.append({"role": "assistant", "content": response.content})
        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            args = block.input if isinstance(block.input, dict) else json.loads(block.input)
            try:
                out = run_tool(block.name, args, df, report)
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": json.dumps(out, default=str, ensure_ascii=False)[:20000]})
                calls.append({"tool": block.name, "input": args})
            except (ToolError, KeyError, TypeError, ValueError) as e:
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": str(e), "is_error": True})
                calls.append({"tool": block.name, "input": args, "error": str(e)})
        messages.append({"role": "user", "content": results})

    return AskResponse(answer="I couldn't finish within the step limit. Try a more specific question.", source="llm", tool_calls=calls)
