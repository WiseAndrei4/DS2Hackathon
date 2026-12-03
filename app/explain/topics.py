"""Fixed, broad explanations of a dataset: one per button in the UI.

No free-text understanding is involved: each topic is a deterministic,
deliberately thorough walk through one side of the data (what it is, every
field, how reliable it is, what stands out, what is happening now, what comes
next, what could be built and how the models work). Every number comes from
the analysis report, the live data or the trained models.
"""
from __future__ import annotations

from collections import defaultdict

from app.analysis.insights import fmt
from app.explain.charts import Charts
from app.explain.qa import method_words
from app.explain.regional import Regional
from app.models import AskResponse, Report

TYPE_WORDS = {
    "timestamp": "a date and time",
    "numeric": "a measured number",
    "categorical": "a category (one of a small set of values)",
    "identifier": "an ID that tells records apart",
    "geo_lat": "a latitude (north–south position on the map)",
    "geo_lon": "a longitude (east–west position on the map)",
    "text": "free text",
    "boolean": "a yes/no flag",
}

KIND_WORDS = {
    "status": "What the data shows at the moment",
    "forecast": "What is expected next",
    "recommendation": "Suggested actions",
    "trend": "Long-term rises and falls",
    "seasonality": "Repeating daily or weekly patterns",
    "correlation": "Values that move together",
    "segment": "Differences between groups",
    "anomaly": "Unusual records",
    "data_freshness": "How up to date the data is",
    "accessibility": "Accessibility",
    "maintenance": "Maintenance",
}

# topic id -> (button label, needs a live Cluj feed)
TOPICS: dict[str, tuple[str, bool]] = {
    "overview": ("What is this data?", False),
    "fields": ("Every field explained", False),
    "quality": ("How reliable is it?", False),
    "findings": ("Everything that stands out", False),
    "anomalies": ("Unusual records", False),
    "now": ("What is happening right now", True),
    "forecast": ("What happens in the next hour", True),
    "planning": ("What the city could build or change", True),
    "models": ("How the forecasts work", True),
}


# What the UI offers: two views, each made of the topics above, in reading order.
GROUPS: dict[str, tuple[str, tuple[str, ...]]] = {
    "about": ("What is this data?", ("overview", "fields", "quality")),
    "analysis": ("Analyze the data", ("now", "forecast", "planning", "findings", "anomalies", "models")),
}
SECTION_TITLES = {"overview": "In brief", "fields": "Every field", "quality": "How reliable it is",
                  "findings": "Everything else that stands out", "anomalies": "Unusual records",
                  "models": "How the forecasts work"}


class Explainer:
    def __init__(self, qa):
        self.qa = qa  # reuses the computations in QA for the live-feed topics
        self.ml = qa.ml
        self.charts = Charts(qa.pipeline, qa.ml)
        self.regional = Regional(qa.pipeline, qa.ml)

    def feed_of(self, dataset_id: str) -> str | None:
        feed = dataset_id.removesuffix("@history")
        return feed if self.ml.available(feed) else None

    def topics(self, dataset_id: str) -> list[dict]:
        """The two views the UI shows. The single topics stay available through explain()."""
        return [{"id": g, "label": label} for g, (label, _) in GROUPS.items()]

    def parts(self, dataset_id: str) -> list[dict]:
        """Every single topic this dataset supports, with its label."""
        key = dataset_id.removesuffix("@history")
        if self.regional.handles(key):
            extra = self.regional.topics(key)
            return [{"id": k, "label": extra.get(k) or label} for k, (label, needs) in TOPICS.items()
                    if not needs or k in extra]
        live = self.feed_of(dataset_id) is not None
        return [{"id": k, "label": label} for k, (label, needs) in TOPICS.items() if live or not needs]

    def explain(self, topic: str, dataset_id: str, report: Report) -> AskResponse:
        if topic in GROUPS:
            return self._group(topic, dataset_id, report)
        if topic not in TOPICS:
            raise KeyError(topic)
        key = dataset_id.removesuffix("@history")
        if TOPICS[topic][1] and self.regional.handles(key):
            if topic not in self.regional.topics(key):
                return AskResponse(answer="This explanation is not available for this dataset.", source="rules")
            text, charts = self.regional.explain(topic, key, report)
            return AskResponse(answer=text, source="ml", charts=charts,
                               tool_calls=[{"tool": "explain", "input": {"topic": topic}}])
        feed = self.feed_of(dataset_id)
        if TOPICS[topic][1] and not feed:
            return AskResponse(answer="This explanation needs one of the live Cluj feeds (bikes, parking, vehicles); "
                                      "this dataset is not one of them.", source="rules")
        calls: list[dict] = [{"tool": "explain", "input": {"topic": topic}}]
        text = getattr(self, "_" + topic)(report, feed, calls)
        charts = self.charts.build(topic, report, feed, dataset_id)
        return AskResponse(answer=text, source="ml" if feed else "rules", tool_calls=calls, charts=charts)

    def _group(self, group: str, dataset_id: str, report: Report) -> AskResponse:
        available = {p["id"]: p["label"] for p in self.parts(dataset_id)}
        sections, said, calls, source = [], "", [], "rules"
        for topic in GROUPS[group][1]:
            if topic not in available or (topic == "anomalies" and not report.anomalies):
                continue
            if topic == "findings":  # only what the sections above have not said yet
                skip = {"forecast"} if "forecast" in {s["id"] for s in sections} else set()
                text = self._findings_except(report, said, skip)
                if not text:
                    continue
                a = AskResponse(answer=text, source="rules",
                                charts=self.charts.build("findings", report, self.feed_of(dataset_id), dataset_id))
            else:
                a = self.explain(topic, dataset_id, report)
            said += a.answer
            calls += a.tool_calls
            source = "ml" if a.source == "ml" else source
            title = SECTION_TITLES.get(topic) or available[topic]
            sections.append({"id": topic, "title": title, "text": a.answer, "charts": a.charts})
        answer = "\n\n".join(f"## {s['title']}\n\n{s['text']}" for s in sections)
        return AskResponse(answer=answer, source=source, tool_calls=calls, sections=sections,
                           charts=[c for s in sections for c in s["charts"]])

    @staticmethod
    def _findings_except(r: Report, said: str, skip_kinds=frozenset()) -> str:
        items = [i for i in sorted(r.insights, key=lambda i: -i.score)
                 if i.title not in said and i.kind not in skip_kinds]
        if not items:
            return ""
        by = defaultdict(list)
        for i in items:
            by[i.kind].append(i)
        out = []
        for kind, xs in by.items():
            out.append(f"**{KIND_WORDS.get(kind, kind.replace('_', ' ').capitalize())}**")
            out += [f"- **{i.title}.** {i.detail}" for i in xs]
        return "\n".join(out)

    # ------------------------------------------------------------------ any dataset
    def _overview(self, r: Report, feed, calls) -> str:
        d = r.dataset
        out = [f"**{d.title}**"]
        if d.description:
            out.append(d.description)
        where = {"local": "a file shipped with this agent", "connector": "a DS2 data-space connector transfer",
                 "endpoints": f"the {d.extra.get('region_name', 'Cluj-Napoca, Romania')} pilot on the DS2 data plane"
                 }.get(d.source, d.source)
        out.append(f"It comes from {where}.")
        ts = [p for p in r.profile if p.semantic_type == "timestamp"]
        if ts and ts[0].stats.get("min"):
            s = ts[0].stats
            line = f"The records run from **{str(s['min'])[:16]}** to **{str(s['max'])[:16]}**"
            if s.get("typical_interval"):
                line += f", usually one every {s['typical_interval']}"
            out.append(line + ".")
        if d.extra.get("live_snapshot"):
            out.append("This is a live snapshot: it shows the situation at the moment it was fetched, "
                       "and is refreshed every few minutes.")
        groups = defaultdict(list)
        for p in r.profile:
            groups[p.semantic_type].append(p.label + (f" ({p.unit})" if p.unit else ""))
        out.append(f"\n**What it records** ({r.rows:,} records)")
        for t, names in groups.items():
            out.append(f"- {TYPE_WORDS.get(t, t).capitalize()}: {', '.join(names)}")
        if any(t in groups for t in ("geo_lat", "geo_lon")):
            out.append("\nBecause it has coordinates, every record can be placed on a map.")
        grade = "good" if r.quality_score >= 80 else "fair" if r.quality_score >= 60 else "poor"
        out.append(f"\nOverall data quality is **{grade}** ({r.quality_score:.0f}/100).")
        return "\n".join(out)

    def _fields(self, r: Report, feed, calls) -> str:
        out = [f"{r.dataset.title} has {r.columns} fields. Here is each one in plain words.\n"]
        for p in r.profile:
            lines = [f"**{p.label}**" + (f" — column `{p.name}`" if p.label != p.name else "")]
            what = TYPE_WORDS.get(p.semantic_type, p.semantic_type)
            lines.append(f"- What it is: {what}" + (f", measured in {p.unit}" if p.unit else "") + ".")
            if p.missing_pct:
                lines.append(f"- Missing in {p.missing_pct:.1f}% of records.")
            else:
                lines.append("- Filled in for every record.")
            lines.append(f"- {p.unique:,} different values.")
            s = p.stats
            if s.get("mean") is not None:
                lines.append(f"- Ranges from {fmt(s.get('min'))} to {fmt(s.get('max'))}; average {fmt(s.get('mean'))}, "
                             f"middle value {fmt(s.get('50%'))}. Half of all records lie between "
                             f"{fmt(s.get('25%'))} and {fmt(s.get('75%'))}.")
            elif s.get("top"):
                top = list(s["top"].items())[:6]
                lines.append("- Most common: " + ", ".join(f"{k} ({v:,}×)" for k, v in top) + ".")
            elif s.get("min") is not None:
                lines.append(f"- From {str(s['min'])[:19]} to {str(s['max'])[:19]}.")
            if p.examples:
                lines.append("- Examples: " + ", ".join(str(e) for e in p.examples[:5]) + ".")
            out.append("\n".join(lines) + "\n")
        return "\n".join(out)

    def _quality(self, r: Report, feed, calls) -> str:
        grade = "good" if r.quality_score >= 80 else "fair" if r.quality_score >= 60 else "poor"
        out = [f"Data quality score: **{r.quality_score:.0f}/100 ({grade})**.",
               "The score starts at 100 and loses points for every problem found: missing values, duplicate "
               "records, impossible or out-of-range values, inconsistent formats and stale data. "
               "Above 80 the data can be used as it is; 60–80 means use it with care; below 60 the problems "
               "can change the conclusions."]
        sev_words = {"critical": "Serious problems", "warning": "Things to watch", "info": "Minor notes"}
        for sev in ("critical", "warning", "info"):
            items = [i for i in r.quality_issues if i.severity == sev]
            if items:
                out.append(f"\n**{sev_words[sev]}**")
                out += [f"- {i.message}" + (f" ({i.affected_rows:,} records)" if i.affected_rows else "") for i in items]
        if not r.quality_issues:
            out.append("\nNo problems were found.")
        if r.normalization:
            out.append("\n**What the agent cleaned before analysing**")
            out += [f"- **{s.column}**: {s.detail}" for s in r.normalization]
            out.append("\nThe cleaned version can be downloaded with “Download the cleaned data (CSV)”.")
        else:
            out.append("\nNothing needed cleaning.")
        return "\n".join(out)

    def _findings(self, r: Report, feed, calls) -> str:
        if not r.insights:
            return "Nothing notable stood out in this data."
        by = defaultdict(list)
        for i in sorted(r.insights, key=lambda i: -i.score):
            by[i.kind].append(i)
        out = [f"The analysis found **{len(r.insights)} things worth knowing**, grouped by type."]
        for kind, items in by.items():
            out.append(f"\n**{KIND_WORDS.get(kind, kind.replace('_', ' ').capitalize())}**")
            out += [f"- **{i.title}.** {i.detail}" for i in items]
        return "\n".join(out)

    def _anomalies(self, r: Report, feed, calls) -> str:
        out = ["An unusual record is one whose combination of values is far from the rest — for example a very "
               "high value together with a very low one that normally go together. They are found by a "
               "model that measures how easily a record can be separated from all the others. "
               "Unusual does not mean wrong: it can be a real event, or a sensor or entry error worth checking."]
        if not r.anomalies:
            return "\n\n".join(out + ["No unusual records were found in this data."])
        out.append(f"\n**{len(r.anomalies)} unusual records** out of {r.rows:,} "
                   f"({100 * len(r.anomalies) / max(r.rows, 1):.1f}%). The most unusual:")
        nums = {p.name: p for p in r.profile if p.semantic_type == "numeric" and p.stats.get("mean") is not None}
        for a in r.anomalies[:10]:
            odd = []
            for col, p in nums.items():
                v = a.get(col)
                std = p.stats.get("std") or 0
                if isinstance(v, (int, float)) and std:
                    z = (v - p.stats["mean"]) / std
                    if abs(z) >= 2:
                        odd.append((abs(z), f"{p.label} {fmt(v)}" + (f" {p.unit}" if p.unit else "")
                                    + f" ({'far above' if z > 0 else 'far below'} the usual {fmt(p.stats['mean'])})"))
            label = next((str(a[k]) for k in a if not k.startswith("_") and isinstance(a[k], str)), "Record")
            why = "; ".join(t for _, t in sorted(odd, reverse=True)[:3]) or "an unusual mix of otherwise normal values"
            out.append(f"- **{label}**: {why}.")
        return "\n".join(out)

    # ------------------------------------------------------------------ live Cluj feeds
    def _now(self, r: Report, feed, calls) -> str:
        qa = self.qa
        if feed == "parking":
            return ("Each car park reports how many spaces are free. Below are the ones with the most room, "
                    "then the overall picture.\n\n" + qa._parking_now("", feed, r, calls)
                    + "\n\n" + self._findings_of(r, ("status",)))
        if feed == "bikes":
            return ("Each bike-sharing station reports its bikes and its free docks (places to return a bike).\n\n"
                    "**Where to get a bike**\n\n" + qa._bikes_now("", feed, r, calls)
                    + "\n\n**Where to return a bike**\n\n" + qa._docks_now("", feed, r, calls)
                    + "\n\n" + self._findings_of(r, ("status",)))
        return ("Every bus, trolleybus and tram sends its position and speed. Grouping them by area shows where "
                "public transport is slow, which is where traffic is heavy.\n\n" + qa._traffic_now("", feed, r, calls)
                + "\n\n" + self._findings_of(r, ("status",)))

    def _forecast(self, r: Report, feed, calls) -> str:
        f = self.ml.forecast(feed)
        calls.append({"tool": "forecast", "input": {"feed": feed}})
        whole = feed != "vehicles"  # bikes and spaces are counts; speeds keep one decimal
        num = (lambda v: f"{v:,.0f}") if whole else (lambda v: f"{v:.1f}")
        intro = (f"The forecast predicts **{f.target}** ({f.unit}) 15, 30 and 60 minutes ahead, from "
                 f"{f.history_snapshots} recorded snapshots ({f.history_hours} h of history).")
        if not f.predictions:
            return intro + "\n\nThere is not enough history yet to forecast; it builds up while the agent runs."
        out = [intro]
        hs = sorted({int(k[1:]) for p in f.predictions for k in p.forecast})
        now = sum(p.now or 0 for p in f.predictions)
        agg = "on average" if feed == "vehicles" else "in total"
        n = len(f.predictions)
        div = n if feed == "vehicles" else 1
        out.append(f"\n**Overall ({agg}, {n} {'areas' if feed == 'vehicles' else 'locations'})**")
        out.append(f"- Now: {num(now / div)} {f.unit}")
        for h in hs:
            out.append(f"- In {h} min: {num(sum(p.forecast.get(f'+{h}', p.now or 0) for p in f.predictions) / div)} {f.unit}")
        last = f"+{hs[-1]}"
        flagged = [p for p in f.predictions if p.flag]
        if flagged:
            out.append("\n**Places flagged**")
            out += [f"- **{p.name}**: {p.flag} ({num(p.now or 0)} now → {num(p.forecast.get(last, 0))} in {hs[-1]} min)"
                    for p in flagged[:12]]
        change = lambda p: p.forecast.get(last, p.now or 0) - (p.now or 0)
        step = 0.5 if whole else 0.05  # smaller moves round to "no change"
        downs = sorted((p for p in f.predictions if change(p) <= -step), key=change)
        ups = sorted((p for p in f.predictions if change(p) >= step), key=change, reverse=True)
        for title, ps in ((f"Biggest drops in the next {hs[-1]} min", downs), (f"Biggest rises in the next {hs[-1]} min", ups)):
            out.append(f"\n**{title}**")
            out += ([f"- **{p.name}**: {num(p.now or 0)} → {num(p.forecast.get(last, 0))}" for p in ps[:6]]
                    or ["- None expected."])
        out.append("\n**How far to trust it**")
        for h in hs:
            line = self.qa._method_line(f, h)
            if line:
                out.append(f"- {line}")
        return "\n".join(out)

    def _planning(self, r: Report, feed, calls) -> str:
        p = self.ml.plan()
        calls.append({"tool": "plan", "input": {}})
        out = ["These suggestions combine all the live feeds: where bikes are used most but stations are far apart, "
               "where buses crawl along the same roads, where people live far from a stop, and which car parks "
               "are full most of the time."]
        names = {"new_bike_station": "New bike stations", "bus_or_bike_lane": "Bus or bike lanes",
                 "transit_gap": "Areas missing public transport", "mobility_hub": "Car parks that are often full",
                 "rebalance": "Bike stations to refill or empty"}
        by = defaultdict(list)
        for rec in p.recommendations:
            by[rec.kind].append(rec)
        for kind, recs in by.items():
            out.append(f"\n**{names.get(kind, kind)}**")
            out += [f"- **{x.title}.** {x.detail}" for x in recs[:8]]
        if not p.recommendations:
            out.append("\nNo suggestions yet.")
        if p.site_model:
            out.append(f"\n_Bike station sites: {method_words(p.site_model.method)}; {p.site_model.note}._")
        if p.notes:
            out.append("\n" + " ".join(p.notes))
        return "\n".join(out)

    def _models(self, r: Report, feed, calls) -> str:
        return self.qa._model_info("", feed, r, calls)

    @staticmethod
    def _findings_of(r: Report, kinds) -> str:
        items = [i for i in r.insights if i.kind in kinds]
        return "\n".join(f"- **{i.title}.** {i.detail}" for i in items[:8])
