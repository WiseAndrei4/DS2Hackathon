"""Question answering without an external AI service.

A small text classifier (character n-gram TF-IDF + logistic regression,
trained on the example questions below, English and Romanian) decides what
a question asks for. Station, car park and route names are matched fuzzily
against the live data, and "in 30 minutes" / "in an hour" sets the forecast
horizon. The answer is then computed from the data and the models, so every
number in it is exact.
"""
from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from functools import lru_cache

import numpy as np
import pandas as pd

from app.analysis.insights import fmt
from app.models import AskResponse, Report

METHOD_WORDS = {"xgboost": "model forecast", "persistence": "no change (no usable model yet)",
                "heuristic": "rule of thumb (no trained model yet)"}


def method_words(method: str) -> str:
    return METHOD_WORDS.get(method, method)

MIN_CONFIDENCE = 0.22

EXAMPLES: dict[str, list[str]] = {
    "parking_now": [
        "where can I park", "free parking spaces", "how many free spaces at Parking Motilor", "is there parking available",
        "which car park has space", "car park occupancy now", "where should I park my car", "unde pot parca",
        "locuri libere in parcare", "is Parcare Unirii full", "parking near the centre", "best car park right now"],
    "parking_forecast": [
        "will the car park be full in 30 minutes", "will Parking Motilor fill up", "parking in an hour",
        "how many spaces will be free later", "predict parking occupancy", "when will the car park be full",
        "free spaces in 15 minutes", "parking forecast", "se umple parcarea", "cate locuri vor fi libere"],
    "bikes_now": [
        "where can I get a bike", "how many bikes at Piata Detunata", "bikes available now", "nearest station with bikes",
        "which stations are empty", "is there a bike at the library", "unde gasesc o bicicleta", "biciclete disponibile",
        "bike sharing status", "stations with bikes"],
    "docks_now": [
        "where can I return a bike", "free docks", "which station has space to return", "where to leave the bike",
        "stations that are full", "empty docks near", "unde las bicicleta", "locuri libere pentru bicicleta", "drop off the bike",
        "park my bike at a station", "space to leave a bike"],
    "bikes_forecast": [
        "will Piata Detunata run out of bikes", "bikes in an hour", "will there be bikes later", "forecast bikes",
        "predict bike availability", "how many bikes in 30 minutes", "will the station be empty soon",
        "vor fi biciclete peste o ora"],
    "rebalance": [
        "which stations need rebalancing", "where should we bring bikes", "refill stations", "move bikes between stations",
        "stations that will run empty", "bike redistribution plan", "rebalancing priorities",
        "which stations need more bikes", "where to take bikes away", "stations that need bikes delivered"],
    "traffic_now": [
        "how is the traffic", "how fast are the buses", "where is congestion", "traffic right now",
        "where are buses slow", "public transport speed", "is there a traffic jam", "cum e traficul", "aglomeratie",
        "slowest areas for buses"],
    "traffic_forecast": [
        "will traffic get worse", "congestion in the next hour", "predict traffic", "traffic forecast",
        "will buses slow down later", "how will traffic change", "traffic in 30 minutes", "cum va fi traficul"],
    "route_status": [
        "how many buses on route 24", "where is line 35", "vehicles on route 9", "is line 101 running",
        "how fast is route 30", "buses on line 25", "cate autobuze pe linia 24", "tram line 101"],
    "plan_bike_stations": [
        "where should new bike stations be built", "best place for a new bike station", "where to add bike sharing",
        "expand bike sharing", "new station locations", "unde ar trebui statii noi de biciclete",
        "which areas lack bike stations", "bike station coverage gaps"],
    "plan_lanes": [
        "where do we need bus lanes", "where should bike lanes go", "bus priority lane", "which roads need a bike lane",
        "where should public transport be improved", "new bike lanes", "unde e nevoie de banda de autobuz",
        "piste de biciclete", "where are new lanes needed", "corridors to improve"],
    "plan_transit": [
        "where is public transport missing", "where should a new bus line go", "new bus stop locations",
        "which areas need more buses", "where to extend a tram line", "public transport coverage gaps",
        "areas poorly served by public transport", "unde lipseste transportul public", "statie noua de autobuz",
        "where should new public transport pop up"],
    "plan_parking": [
        "do we need more parking", "park and ride", "which car parks are always full", "mobility hub",
        "where to build parking", "parking pressure", "parcari mereu pline", "where is parking demand highest"],
    "plan_all": [
        "what should the city build", "infrastructure recommendations", "where should new infrastructure pop up",
        "planning recommendations", "what to improve in the city", "where should new stations appear",
        "ce ar trebui construit", "investment priorities"],
    "model_info": [
        "how accurate is the forecast", "how does the model work", "can I trust the prediction", "what model do you use",
        "model accuracy", "how was it trained", "xgboost", "what drives the forecast"],
    "quality": [
        "is the data reliable", "data quality", "are there problems with the data", "missing values", "is the data fresh",
        "which data is wrong", "calitatea datelor"],
    "summary": [
        "summarize", "what does this data say", "give me an overview", "what is happening", "explain this dataset",
        "key findings", "rezumat", "what is interesting here"],
}

NEEDS = {"parking_now": "parking", "parking_forecast": "parking", "plan_parking": "parking",
         "bikes_now": "bikes", "docks_now": "bikes", "bikes_forecast": "bikes", "rebalance": "bikes",
         "plan_bike_stations": "bikes", "traffic_now": "vehicles", "traffic_forecast": "vehicles",
         "route_status": "vehicles", "plan_lanes": "vehicles", "plan_transit": "vehicles"}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).strip()


@lru_cache
def classifier():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    texts, labels = zip(*[(norm(q), k) for k, qs in EXAMPLES.items() for q in qs])
    model = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True),
                          LogisticRegression(C=8.0, max_iter=2000))
    return model.fit(texts, labels)


def classify(question: str) -> tuple[str, float]:
    model = classifier()
    p = model.predict_proba([norm(question)])[0]
    i = int(np.argmax(p))
    return str(model.classes_[i]), float(p[i])


def horizon(question: str) -> int:
    q = norm(question)
    m = re.search(r"(\d+)\s*(min|minute|minutes|minut|minute)\b", q)
    if m:  # the first horizon that covers the asked time
        return next((h for h in (15, 30, 60) if int(m.group(1)) <= h), 60)
    if re.search(r"\b(hour|ora|an hour|one hour|later|tarziu)\b", q):
        return 60
    if re.search(r"\b(soon|curand)\b", q):
        return 15
    return 30


def match_name(question: str, names: list[str], threshold: float = 0.82) -> str | None:
    """Best name whose words appear (approximately) in the question."""
    q = norm(question).split()
    best, score = None, threshold
    for name in names:
        n = norm(name)
        k = len(n.split())
        if not k:
            continue
        for i in range(max(1, len(q) - k + 1)):
            s = SequenceMatcher(None, n, " ".join(q[i:i + k])).ratio()
            if s > score:
                best, score = name, s
    return best


def route_of(question: str) -> str | None:
    m = re.search(r"\b(?:route|line|linia|linie|bus|autobuz|tram|tramvai|troleibuz|trolleybus)\s*(?:nr\.?|no\.?|#)?\s*(\d{1,3}[a-z]?)\b",
                  norm(question))
    return m.group(1) if m else None


# --------------------------------------------------------------------------- answers

class QA:
    def __init__(self, pipeline, ml):
        self.pipeline = pipeline
        self.ml = ml

    def _live(self, feed: str) -> pd.DataFrame:
        return self.pipeline.frame(feed)

    def answer(self, question: str, dataset_id: str, report: Report) -> AskResponse:
        intent, conf = classify(question)
        calls = [{"tool": "intent", "input": {"intent": intent, "confidence": round(conf, 2)}}]
        if conf < MIN_CONFIDENCE:
            return AskResponse(answer=self._help(), source="rules", tool_calls=calls)
        need = NEEDS.get(intent)
        if need and not self.ml.available(need):
            return AskResponse(answer=f"That needs the {need} feed, which is not configured here.", source="rules",
                               tool_calls=calls)
        fn = getattr(self, "_" + intent)
        text = fn(question, dataset_id, report, calls)
        return AskResponse(answer=text, source="ml", tool_calls=calls)

    def _help(self) -> str:
        return ("I'm not sure what you're asking. I can answer questions like:\n"
                "- Where can I park right now? Will Parking Motilor be full in 30 minutes?\n"
                "- Where can I get / return a bike? Will Piata Detunata run out of bikes?\n"
                "- How is traffic? How many buses are on line 24? Will traffic get worse?\n"
                "- Where should new bike stations, bus/bike lanes or bus stops go? Which car parks are always full?\n"
                "- How accurate is the forecast? Is the data reliable?")

    # ---- parking
    def _parking_now(self, q, ds, rep, calls):
        df = self._live("parking")
        calls.append({"tool": "live", "input": {"feed": "parking"}})
        name = match_name(q, df["car_park"].dropna().tolist())
        live = df[df["free_spaces"].notna()]
        if name:
            r = df[df["car_park"] == name].iloc[0]
            if pd.isna(r["free_spaces"]):
                return f"**{name}** sends no live occupancy right now."
            eta = (f" At the last 15 minutes' rate it could be full in about {int(r['minutes_to_full'])} min."
                   if pd.notna(r.get("minutes_to_full")) else "")
            return (f"**{name}**: {int(r['free_spaces'])} of {int(r['capacity'])} spaces free "
                    f"({r['occupancy_pct']:.0f}% occupied, {r['status']}).{eta}")
        best = live.nlargest(3, "free_spaces")
        return ("Most free spaces right now:\n" + "\n".join(
            f"- **{r['car_park']}**: {int(r['free_spaces'])} free of {int(r['capacity'])} ({r['occupancy_pct']:.0f}% full)"
            for _, r in best.iterrows())
            + f"\n\nIn total {int(live['free_spaces'].sum())} of {int(live['capacity'].sum())} spaces are free.")

    def _parking_forecast(self, q, ds, rep, calls):
        return self._forecast_answer("parking", q, calls, "free spaces")

    # ---- bikes
    def _bikes_now(self, q, ds, rep, calls, col="bikes_available", word="bikes"):
        df = self._live("bikes")
        calls.append({"tool": "live", "input": {"feed": "bikes"}})
        name = match_name(q, df["station"].dropna().tolist())
        if name:
            r = df[df["station"] == name].iloc[0]
            return (f"**{name}**: {int(r['bikes_available'])} bikes and {int(r['free_docks'])} free docks "
                    f"({r['status']}).")
        ok = df[~df["status"].isin(["inactive", "no data"])]
        top = ok.nlargest(5, col)
        empty = ok[ok[col] == 0]
        return (f"Stations with the most {word}:\n"
                + "\n".join(f"- **{r['station']}**: {int(r[col])}" for _, r in top.iterrows())
                + (f"\n\n{len(empty)} stations have none: {', '.join(empty['station'].head(6))}." if len(empty) else ""))

    def _docks_now(self, q, ds, rep, calls):
        return self._bikes_now(q, ds, rep, calls, col="free_docks", word="free docks to return a bike")

    def _bikes_forecast(self, q, ds, rep, calls):
        return self._forecast_answer("bikes", q, calls, "bikes")

    def _rebalance(self, q, ds, rep, calls):
        f = self.ml.forecast("bikes")
        calls.append({"tool": "forecast", "input": {"feed": "bikes"}})
        flagged = [p for p in f.predictions if p.flag]
        empty = [p for p in f.predictions if p.now is not None and p.now <= 1]
        lines = [f"- **{p.name}**: {p.flag} ({fmt(p.now)} now → {fmt(p.forecast.get('+60'))} in 1 h)" for p in flagged]
        lines += [f"- **{p.name}**: empty now" for p in empty[:8]]
        if not lines:
            return "No station is empty or expected to run empty or full within the hour."
        return "Bring bikes to / take bikes from:\n" + "\n".join(lines) + "\n\n" + self._method_line(f)

    # ---- traffic
    def _traffic_now(self, q, ds, rep, calls):
        from app.ml import traffic
        df = self._live("vehicles")
        calls.append({"tool": "live", "input": {"feed": "vehicles"}})
        area = traffic.from_snapshot(df)
        live = df[df["in_service"] & df["status"].isin(["moving", "stopped"])]
        if area.empty:
            return "No vehicle is reporting a current position right now."
        marks = self.ml.landmarks()
        from app.ml.geo import describe_place
        busy = area[area["vehicles"] >= 3].nsmallest(4, "mean_speed")
        return (f"{len(live)} vehicles are reporting right now, averaging {live['speed'].mean():.0f} km/h "
                f"({(live['speed'] > 0).mean() * 100:.0f}% moving).\n\nSlowest busy areas:\n"
                + "\n".join(f"- {describe_place(r['latitude'], r['longitude'], marks)}: {int(r['vehicles'])} vehicles, "
                            f"{r['mean_speed']:.0f} km/h on {int(r['routes'])} routes" for _, r in busy.iterrows()))

    def _traffic_forecast(self, q, ds, rep, calls):
        f = self.ml.forecast("vehicles")
        calls.append({"tool": "forecast", "input": {"feed": "vehicles"}})
        if not f.predictions:
            return "Traffic history is still being recorded; ask again after a few snapshots.\n\n" + self._method_line(f)
        h = horizon(q)
        now = np.mean([p.now for p in f.predictions])
        later = np.mean([p.forecast[f"+{h}"] for p in f.predictions])
        slow = sorted(f.predictions, key=lambda p: p.forecast[f"+{h}"] - p.now)[:4]
        return (f"Average public transport speed: **{now:.1f} km/h now → {later:.1f} km/h in {h} min** "
                f"(over {len(f.predictions)} areas).\n\nBiggest slowdowns expected:\n"
                + "\n".join(f"- {p.name}: {fmt(p.now)} → {fmt(p.forecast[f'+{h}'])} km/h" for p in slow)
                + "\n\n" + self._method_line(f, h))

    def _route_status(self, q, ds, rep, calls):
        route = route_of(q)
        if not route:
            return "Which line? For example: 'how many buses on line 24'."
        df = self._live("vehicles")
        calls.append({"tool": "live", "input": {"feed": "vehicles", "route": route}})
        rid = pd.to_numeric(route, errors="coerce")
        on = df[(df["route_id"] == rid) | (df["route_id"].astype(str) == route)]
        live = on[on["status"].isin(["moving", "stopped"])]
        if on.empty:
            return f"No vehicle is assigned to line {route} right now."
        mv = live[live["speed"] > 0]
        modes = ", ".join(sorted(set(live["mode"].dropna()))) or "vehicles"
        return (f"Line **{route}**: {len(live)} {modes.lower()} reporting now"
                + (f", {len(mv)} moving at {mv['speed'].mean():.0f} km/h on average" if len(mv) else "")
                + (f". {len(on) - len(live)} more assigned but not reporting." if len(on) > len(live) else "."))

    # ---- planning
    def _recs(self, kinds, title, calls, n=5):
        p = self.ml.plan()
        calls.append({"tool": "plan", "input": {"kinds": list(kinds)}})
        rs = [r for r in p.recommendations if r.kind in kinds][:n]
        if not rs:
            return f"No {title} to suggest yet. " + " ".join(p.notes)
        text = "\n".join(f"- **{r.title}.** {r.detail}" for r in rs)
        if p.site_model and "new_bike_station" in kinds:
            text += f"\n\n_Site ranking: {method_words(p.site_model.method)}; {p.site_model.note}._"
        return text

    def _plan_bike_stations(self, q, ds, rep, calls):
        return self._recs(("new_bike_station",), "new bike station locations", calls)

    def _plan_lanes(self, q, ds, rep, calls):
        return self._recs(("bus_or_bike_lane",), "lane corridors", calls)

    def _plan_transit(self, q, ds, rep, calls):
        return self._recs(("transit_gap",), "public transport gaps", calls)

    def _plan_parking(self, q, ds, rep, calls):
        return self._recs(("mobility_hub",), "car parks that are often full", calls)

    def _plan_all(self, q, ds, rep, calls):
        return self._recs(("new_bike_station", "bus_or_bike_lane", "transit_gap", "mobility_hub"), "recommendations",
                          calls, n=8)

    # ---- meta
    def _model_info(self, q, ds, rep, calls):
        feed = ds.removesuffix("@history")
        parts = []
        for f in ([feed] if self.ml.available(feed) else self.ml.feeds):
            fc = self.ml.forecast(f)
            calls.append({"tool": "forecast", "input": {"feed": f}})
            when = next((m.trained_at for m in fc.models if m.trained_at), None)
            parts.append(f"**{fc.target.capitalize()}** ({fc.history_snapshots} snapshots, {fc.history_hours} h of history; "
                         + (f"model trained {when[:16].replace('T', ' ')} UTC" if when else "no trained model yet") + "):\n"
                         + "\n".join(f"- {m.horizon_min} min ahead: {method_words(m.method)}"
                                     + (f", typical error {fmt(m.mae)} {m.unit}" if m.mae is not None else "")
                                     + (f". {m.note}" if m.note else "") for m in fc.models))
        return ("Forecasts come from a machine-learning model (gradient-boosted decision trees) trained on the "
                "snapshots recorded so far. It looks at how each value moved over the last hour, the time of day "
                "and week, and what kind of place it is. Each model is checked on the most recent 20% of the history "
                "it did not train on, against simply assuming no change, and that comparison is shown below.\n\n"
                + "\n\n".join(parts))

    def _quality(self, q, ds, rep, calls):
        issues = [i for i in rep.quality_issues if i.severity != "info"] or rep.quality_issues
        return (f"Data quality score for **{rep.dataset.title}**: {rep.quality_score:.0f}/100.\n"
                + ("\n".join(f"- {i.message}" for i in issues[:6]) if issues else "No issues found."))

    def _summary(self, q, ds, rep, calls):
        return rep.summary

    @staticmethod
    def _method_line(f, h: int = 30) -> str:
        from app.ml.forecast import hlabel
        m = next((m for m in f.models if m.horizon_min == h), None)
        if not m:
            return ""
        at = hlabel(h)
        if m.method == "xgboost":
            if m.mae is None or m.skill is None:
                return f"_Model forecast at {at}; the history is still too short to measure its error._"
            vs = (f"{100 * m.skill:.0f}% better than assuming no change" if m.skill > 0
                  else f"assuming no change scored {fmt(m.baseline_mae)} on the same short history")
            return f"_Model forecast, typical error ±{fmt(m.mae)} {m.unit} at {at} ({vs})._"
        return f"_No usable model for {at} ({m.note}); this assumes no change._"

    def _forecast_answer(self, feed, q, calls, word):
        f = self.ml.forecast(feed)
        h = horizon(q)
        calls.append({"tool": "forecast", "input": {"feed": feed, "horizon_min": h}})
        name = match_name(q, [p.name for p in f.predictions])
        key = f"+{h}"
        if name:
            p = next(p for p in f.predictions if p.name == name)
            cap = f" of {int(p.capacity)}" if p.capacity else ""
            return (f"**{name}**: {fmt(p.now)}{cap} {word} now, about **{fmt(p.forecast[key])}** in {h} min"
                    + (f" ({p.flag})" if p.flag else "") + ".\n\n" + self._method_line(f, h))
        ps = sorted(f.predictions, key=lambda p: p.forecast[key] - (p.now or 0))[:5]
        return (f"Biggest expected drops in {word} over the next {h} min:\n"
                + "\n".join(f"- **{p.name}**: {fmt(p.now)} → {fmt(p.forecast[key])}" + (f" ({p.flag})" if p.flag else "")
                            for p in ps) + "\n\n" + self._method_line(f, h))
