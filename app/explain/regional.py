"""Explanations for the datasets that are not live Cluj feeds: the Murska Sobota
pilot (traffic counters, air stations, bike docks, registers) and Cluj-Napoca's
daily air quality. Same topics and chart specs as the Cluj feeds (topics.py,
charts.py): right now, the next hours, what to build, how the forecasts work.
Every number comes from the cleaned data, app/ml/murska.py or the trained models.
"""
from __future__ import annotations

import logging
from collections import defaultdict

import pandas as pd

from app.analysis import air
from app.analysis.insights import fmt
from app.explain.charts import bar, method_words
from app.ml import murska
from app.ml.forecast import hlabel
from app.models import Report

log = logging.getLogger(__name__)

SI_TS = ("si_traffic", "si_air")
SI_REG = ("si_bikes", "si_settlements", "si_streets", "si_districts")
NOW_LABEL = {"si_traffic": "Traffic in the newest hours", "si_air": "Air quality now",
             "si_bikes": "Where the bike stations are", "si_settlements": "Settlements and bike access",
             "si_streets": "Settlements and bike access", "si_districts": "Settlements and bike access",
             "air": "Air quality lately"}
PLAN_NAMES = {"new_bike_station": "Bike docking stations for settlements without one",
              "peak_hour": "Roads with the sharpest rush hour", "clean_air": "Where the air breaks the EU limit most"}


def line(title, unit, x, series, note=""):
    series = [s for s in series if any(v is not None for v in s["values"])]
    return {"type": "line", "title": title, "unit": unit, "x": x, "series": series, "note": note} if series and x else None


def _v(v, n=1):
    return None if v is None or pd.isna(v) else round(float(v), n)


class Regional:
    def __init__(self, pipeline, ml):
        self.pipeline = pipeline
        self.ml = ml

    # ------------------------------------------------------------------ which topics
    def handles(self, key: str) -> bool:
        return key in SI_TS or key in SI_REG or key == "air"

    def topics(self, key: str) -> dict[str, str]:
        """topic id -> label override ('' keeps the default label)."""
        out = {"now": NOW_LABEL[key]}
        if key in SI_TS and self.ml.available(key):
            out["forecast"] = "What happens in the next hours"
            out["models"] = ""
        if key.startswith("si_"):
            out["planning"] = ""
        return out

    def explain(self, topic: str, key: str, r: Report) -> tuple[str, list[dict]]:
        fn = getattr(self, f"_{topic}")
        text, charts = fn(key, r)
        return text, [c for c in charts if c]

    def _df(self, key: str) -> pd.DataFrame | None:
        try:
            return self.pipeline.frame(key) if key in getattr(self.pipeline.source, "feeds", {}) else None
        except Exception as e:
            log.warning("%s unavailable: %s", key, e)
            return None

    # ------------------------------------------------------------------ now
    def _now(self, key, r):
        return {"si_traffic": self._traffic_now, "si_air": self._air_now, "si_bikes": self._bikes_now,
                "air": self._cluj_air_now}.get(key, self._access_now)(r)

    def _traffic_now(self, r):
        t = murska.traffic_now(self._df("si_traffic"))
        if not t:
            return "No traffic counts to show.", []
        newest = t["newest"].tz_convert(murska.TZ)
        age = (pd.Timestamp.now(tz="UTC") - t["newest"]).days
        out = [f"Each traffic counter reports how many vehicles passed it in every hour. The newest hour the provider "
               f"has published is **{newest:%A %d %B, %H:00}** local time"
               + (f", {age} days ago, so “now” below means that hour." if age >= 1 else ".")]
        out.append("\n**Each counter in that hour, against the usual for that weekday type and hour**")
        c = t["counters"]
        for x in c.itertuples():
            usual = (f", usually {x.usual:.0f} ({'+' if x.now >= x.usual else ''}{100 * (x.now - x.usual) / x.usual:.0f}%)"
                     if x.usual else "")
            stale = f" — silent for the last {x.stale_h:.0f} h of the data" if x.stale_h >= 2 else ""
            out.append(f"- **Counter {x.counter}**: {x.now:.0f} vehicles{usual}; {x.last_24h:,.0f} in its last 24 h "
                       f"({100 * t['share'].get(x.counter, 0):.0f}% of all counted traffic){stale}")
        prof = t["profile"]
        if False in prof and prof[False].notna().sum() >= 20:
            wd = prof[False]
            am, pm = wd.loc[5:11], wd.loc[12:20]
            out.append(f"\n**A typical weekday** (all counters): the morning peak is at {int(am.idxmax()):02d}:00 "
                       f"({am.max():.0f} vehicles/h), the afternoon one at {int(pm.idxmax()):02d}:00 ({pm.max():.0f}); "
                       f"the quietest hour is {int(wd.idxmin()):02d}:00 ({wd.min():.0f}).")
            if True in prof and prof[True].notna().sum() >= 20:
                we = prof[True]
                out.append(f"At weekends the busiest hour is {int(we.idxmax()):02d}:00 ({we.max():.0f} vehicles/h) and a "
                           f"day carries {100 * (we.sum() - wd.sum()) / wd.sum():+.0f}% traffic compared with a weekday.")
        items = []
        for x in c.itertuples():
            items.append({"label": f"Counter {x.counter} · newest hour", "value": _v(x.now, 0)})
            if x.usual:
                items.append({"label": f"Counter {x.counter} · usual", "value": _v(x.usual, 0)})
        hours = [f"{h:02d}:00" for h in range(24)]
        charts = [bar(f"Vehicles in the newest hour ({newest:%a %H:00}) and the usual for that hour", items, "vehicles/h"),
                  line("A typical day, all counters", "vehicles/h", hours,
                       [{"name": n, "values": [_v(prof[k].get(h)) if k in prof else None for h in range(24)]}
                        for k, n in ((False, "weekday"), (True, "weekend"))]),
                  bar("Share of the traffic in the last 24 h", [{"label": f"Counter {k}", "value": _v(100 * v, 0)}
                                                                for k, v in t["share"].items()], "%")]
        l48 = t["last48"]
        if len(l48):
            charts.append(line("The last 48 hours of data, all counters", "vehicles/h",
                               [i.tz_convert(murska.TZ).strftime("%a %H:00") for i in l48.index],
                               [{"name": "vehicles", "values": [_v(v, 0) for v in l48.values]}]))
        return "\n".join(out) + self._findings(r, ("status", "seasonality", "trend")), charts

    def _air_now(self, r):
        a = murska.air_now(self._df("si_air"))
        st = a.get("stations")
        if st is None or st.empty:
            return "No air quality readings to show.", []
        newest = a["newest"].tz_convert(murska.TZ)
        worst = st.iloc[0]
        out = [f"Each station measures particles (PM1, PM2.5, PM10) and some also ozone (O₃) and nitrogen dioxide (NO₂). "
               f"Readings are placed on the **European Air Quality Index**, whose bands run good, fair, moderate, poor, "
               f"very poor, extremely poor. Newest readings: **{newest:%A %d %B, %H:%M}**."]
        if worst["band"]:
            out.append(f"\n**Worst right now: air station {worst['station']}, {worst['band']}** "
                       f"({air.NAMES[worst['driver']]} {worst[worst['driver']]:.0f} µg/m³). {air.ADVICE[worst['band']]}")
        out.append(f"\n**Every station that reported in the last 3 hours, worst first** (µg/m³)")
        for x in st.itertuples():
            vals = ", ".join(f"{air.NAMES[p]} {getattr(x, p):.0f}" for p in ("pm10", "pm25", "pm1", "no2", "o3")
                             if hasattr(x, p) and pd.notna(getattr(x, p)))
            out.append(f"- **Station {x.station}**: {x.band or 'no index'} — {vals}")
        ex = a["exceed"]
        silent = sorted(set(ex.index) - set(st["station"])) if len(ex) else []
        if silent:
            out.append(f"\n_{len(silent)} station{'s have' if len(silent) > 1 else ' has'} not reported in the last 3 hours: "
                       f"{', '.join(silent)}._")
        if len(ex):
            days = ex.attrs.get("days", 0)
            bad = ex[ex > 0]
            out.append(f"\n**The EU daily limit** ({air.EU_PM10_DAY} µg/m³ of PM10, allowed on {air.EU_PM10_DAYS} days a "
                       f"year): over the last {days} days, " + (", ".join(f"station {s} broke it on {n} days"
                                                                         for s, n in bad.head(6).items()) if len(bad)
                                                                else "no station broke it") + ".")
        week = a["week"]
        charts = [bar("PM10 at each station now", [{"label": f"Station {x.station}", "value": _v(getattr(x, "pm10", None), 0),
                                                     "note": x.band or ""} for x in st.itertuples()], "µg/m³",
                      note=f"EU daily limit {air.EU_PM10_DAY} µg/m³; the index calls PM10 above 50 'poor'.")]
        if len(week):
            x = [i.tz_convert(murska.TZ).strftime("%a %d %H:00") for i in week.index]
            series = [{"name": f"{air.NAMES[c]} (station average)", "values": [_v(v, 0) for v in week[c]]} for c in week]
            series.append({"name": "EU daily limit for PM10", "values": [air.EU_PM10_DAY] * len(x)})
            charts.append(line("The last 7 days, average of the stations", "µg/m³", x, series))
        if len(ex):
            charts.append(bar(f"Days over the EU PM10 limit (last {ex.attrs.get('days', 0)} days)",
                              [{"label": f"Station {s}", "value": int(n)} for s, n in ex.items()], "days"))
        d = a["daily"]
        if len(d) >= 3:
            charts.append(line("Daily average of the stations", "µg/m³", [f"{i:%d %b}" for i in d.index],
                               [{"name": air.NAMES[c], "values": [_v(v, 0) for v in d[c]]} for c in d]))
        return "\n".join(out) + self._findings(r, ("status", "seasonality", "trend", "segment")), charts

    def _bikes_now(self, r):
        b = murska.bikes_now(self._df("si_bikes"))
        if not b:
            return "No docking stations to show.", []
        by = b["by_municipality"]
        out = [f"The regional bike hire network has **{len(b['stations'])} docking stations with {b['total_docks']} docks** "
               f"in {len(by)} municipalities. The feed lists each station and its docks; it does not report how many "
               "bikes are parked right now."]
        out.append("\n**By municipality**")
        st = b["stations"]
        muni = st["municipality"] if "municipality" in st else pd.Series(murska.TOWN, index=st.index)
        for m, row in by.iterrows():
            names = ", ".join(f"{s} ({int(d)})" for s, d in zip(st.loc[muni.str.title() == m, "station"],
                                                                 st.loc[muni.str.title() == m, "docks"]))
            out.append(f"- **{m}**: {int(row["stations"])} station{"s" if row["stations"] != 1 else ""}, {int(row['docks'])} docks — {names}")
        text, charts = self._access_now(r, intro=False)
        return ("\n".join(out) + "\n\n" + text,
                [bar("Docks by municipality", [{"label": m, "value": int(x["docks"]), "note": f"{int(x['stations'])} stations"}
                                               for m, x in by.iterrows()], "docks"),
                 bar("Docks per station", [{"label": s, "value": int(d)} for s, d in zip(st["station"], st["docks"])], "docks")]
                + charts)

    def _access_now(self, r, intro=True):
        cov = self.ml.si_coverage()
        if cov.empty:
            return ("Bike access per settlement needs the docking stations together with the settlements or streets "
                    "register.", [])
        served, unserved = cov[cov["stations"] > 0], cov[cov["stations"] == 0]
        out = []
        if intro:
            out.append(f"The municipality of {murska.TOWN} has **{len(cov)} settlements** and **{int(cov['streets'].sum())} "
                       "named streets**. Joining the street and settlement registers with the bike docking stations "
                       "shows which places the bike network reaches.")
        out.append(f"\n**Bike access in the municipality of {murska.TOWN}**: {len(served)} of {len(cov)} settlements have a "
                   "docking station.")
        for x in served.sort_values("stations", ascending=False).itertuples():
            out.append(f"- **{x.settlement}**: {x.stations} stations, {x.docks} docks ({x.station_names}); {x.streets} named streets")
        if len(unserved):
            out.append("\n**No docking station yet** (largest first)")
            for x in unserved.itertuples():
                size = f"{x.streets} named streets" if x.streets else "house numbers only, no named streets"
                out.append(f"- **{x.settlement}**: {size}")
        districts = self._df("si_districts")
        if districts is not None and "district" in districts and intro:
            out.append(f"\nThe town itself is divided into {len(districts)} city districts: "
                       + ", ".join(districts["district"].astype(str)) + ". The provider gives no map for them "
                       "(its geo entities feed is empty), so they cannot yet be matched to streets or stations.")
        charts = [bar("Named streets per settlement", [{"label": x.settlement, "value": int(x.streets),
                                                        "note": f"{x.stations} bike stations" if x.stations else "no bike station"}
                                                       for x in cov.sort_values("streets", ascending=False).itertuples()],
                      "streets"),
                  bar("Bike docking stations per settlement", [{"label": x.settlement, "value": int(x.stations)}
                                                               for x in cov.sort_values("stations", ascending=False).itertuples()],
                      "stations")]
        return "\n".join(out) + (self._findings(r, ("status", "segment"), skip="docking station") if intro else ""), charts

    def _cluj_air_now(self, r):
        df = self._df("air")
        pol = next((p for p in ("pm10", "pm25") if df is not None and p in df), None)
        if not pol:
            return "No air quality values to show.", []
        s = air.daily(df[pol], df["measured_at"], "Europe/Bucharest")
        last_day, last = s.index[-1], s.iloc[-1]
        b = air.band(pol, last)
        name = air.NAMES[pol]
        month = s.groupby([pd.Timestamp(d).strftime("%b %Y") for d in s.index], sort=False).mean()
        out = [f"The provider publishes one value a day: the average {name} for Cluj-Napoca as a whole.",
               f"\n**Latest day, {last_day:%A %d %B}: {last:.0f} µg/m³ — {b}** on the European Air Quality Index. {air.ADVICE[b]}",
               f"\n**Over the last {len(s)} days**: average {s.mean():.0f} µg/m³, worst {s.max():.0f} on {s.idxmax():%d %b}, "
               f"best {s.min():.0f} on {s.idxmin():%d %b}."]
        if pol == "pm10":
            out.append(f"- Above the WHO daily guideline ({air.WHO_DAY['pm10']} µg/m³): {int((s > air.WHO_DAY['pm10']).sum())} days")
            out.append(f"- Above the EU daily limit ({air.EU_PM10_DAY} µg/m³, allowed {air.EU_PM10_DAYS} days a year): "
                       f"{int((s > air.EU_PM10_DAY).sum())} days")
        last7, prev = s.iloc[-7:].mean(), s.iloc[-14:-7].mean() if len(s) >= 14 else None
        if prev:
            out.append(f"- Last 7 days {last7:.0f} µg/m³ against {prev:.0f} the week before ({100 * (last7 - prev) / prev:+.0f}%)")
        x = [f"{d:%d %b}" for d in s.index]
        series = [{"name": name, "values": [_v(v, 0) for v in s.values]}]
        if pol == "pm10":
            series += [{"name": "EU daily limit", "values": [air.EU_PM10_DAY] * len(x)},
                       {"name": "WHO guideline", "values": [air.WHO_DAY["pm10"]] * len(x)}]
        dow = s.groupby([pd.Timestamp(d).day_name() for d in s.index]).mean()
        order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        charts = [line(f"{name} per day, Cluj-Napoca", "µg/m³", x, series),
                  bar(f"{name} by month", [{"label": m, "value": _v(v, 0)} for m, v in month.items()], "µg/m³"),
                  bar(f"{name} by day of the week", [{"label": d, "value": _v(dow.get(d), 0)} for d in order if d in dow],
                      "µg/m³", vertical=True),
                  bar("Days in each index band", [{"label": k, "value": int(v)} for k, v in
                                                   pd.Series([air.band(pol, v) for v in s]).value_counts()
                                                   .reindex(air.BANDS).dropna().items()], "days")]
        return "\n".join(out) + self._findings(r, ("status", "trend", "seasonality", "anomaly")), charts

    # ------------------------------------------------------------------ forecast
    def _forecast(self, key, r):
        f = self.ml.forecast(key)
        hs = list(self.ml.horizons(key))
        traffic = key == "si_traffic"
        at = pd.Timestamp(f.at).tz_convert(murska.TZ) if f.at else None
        what = "vehicles per hour at each traffic counter" if traffic else "PM10 at each air station"
        out = [f"The forecast predicts **{what}** {', '.join(hlabel(h) for h in hs[:-1])} and {hlabel(hs[-1])} after the "
               f"newest published hour" + (f" (**{at:%A %d %B, %H:00}**)" if at is not None else "")
               + f", learning from {f.history_snapshots:,} hours of the provider's history."]
        if not f.predictions:
            return "\n".join(out + ["\nThere is no history to forecast from."]), []
        trained = any(m.method == "xgboost" for m in f.models)
        if not trained:
            out.append("\n_No trained model yet, so every value below assumes no change. Train it with ./run.sh or "
                       "scripts/train.py._")
        agg = sum if traffic else (lambda xs: sum(xs) / max(len(xs), 1))
        fmt = (lambda v: "–" if v is None else f"{v:,.0f}")
        now = agg([p.now or 0 for p in f.predictions])
        out.append(f"\n**{'All counters together' if traffic else 'Average of the stations'}**")
        out.append(f"- Now: {fmt(now)} {f.unit}" + ("" if traffic else f" ({air.band('pm10', now)})"))
        for h in hs:
            v = agg([p.forecast.get(f"+{h}", p.now or 0) for p in f.predictions])
            out.append(f"- In {hlabel(h)}: {fmt(v)} {f.unit}" + ("" if traffic else f" ({air.band('pm10', v)})"))
        out.append(f"\n**{'Each counter' if traffic else 'Each station'}**")
        for p in sorted(f.predictions, key=lambda p: -(p.forecast.get(f"+{hs[-1]}", 0))):
            path = " → ".join([fmt(p.now)] + [fmt(p.forecast.get(f"+{h}")) for h in hs])
            out.append(f"- **{p.name}**: {path} {f.unit}" + (f" — _{p.flag}_" if p.flag else ""))
        out.append("\n**How far to trust it**")
        out += [f"- {self.ml_line(f, h)}" for h in hs]
        from app.explain.charts import Charts
        charts = Charts(self.pipeline, self.ml)._forecast(r, key, key)
        if not traffic:
            charts.append(bar(f"PM10 expected in {hlabel(hs[-1])}", [
                {"label": p.name, "value": _v(p.forecast.get(f"+{hs[-1]}"), 0),
                 "note": air.band("pm10", p.forecast.get(f"+{hs[-1]}")) or ""} for p in f.predictions], "µg/m³"))
        return "\n".join(out), charts

    @staticmethod
    def ml_line(f, h):
        from app.explain.qa import QA
        return QA._method_line(f, h)

    # ------------------------------------------------------------------ models
    def _models(self, key, r):
        f = self.ml.forecast(key)
        when = next((m.trained_at for m in f.models if m.trained_at), None)
        series = "counter" if key == "si_traffic" else "station"
        out = [f"Forecasts come from gradient-boosted decision trees (XGBoost), one model per horizon, trained on the "
               f"provider's hourly history ({f.history_snapshots:,} hours in the data read now). Each model predicts the "
               f"change from the newest hour, from: the value now; how it changed over the last hour and the last 3 "
               f"hours; the change since the same hour yesterday; the time of day and the day of the week; and which "
               f"{series} it is. It is checked on the most recent 20% of the history it did not train on, against "
               "simply assuming no change.",
               f"\n**{f.target[:1].upper() + f.target[1:]}** — " + (f"trained {when[:16].replace('T', ' ')} UTC" if when
                                                      else "no trained model yet (./run.sh or scripts/train.py)")]
        for m in f.models:
            out.append(f"- {hlabel(m.horizon_min)} ahead: {method_words(m.method)}"
                       + (f", typical error {fmt(m.mae)} {m.unit}" if m.mae is not None else "")
                       + (f" (no change: {fmt(m.baseline_mae)})" if m.baseline_mae is not None else "")
                       + (f". Looks most at: {', '.join(m.top_features[:4])}" if m.top_features else "")
                       + (f". {m.note}" if m.note else ""))
        from app.explain.charts import Charts
        return "\n".join(out), Charts(self.pipeline, self.ml)._models(r, key, key)

    # ------------------------------------------------------------------ planning
    def _planning(self, key, r):
        p = self.ml.plan_si()
        out = ["These suggestions join Murska Sobota's datasets: the bike docking stations with the settlement and "
               "street registers (which places the bike network misses), the traffic counters (where the rush hour is "
               "sharpest) and the air stations (where PM10 breaks the EU limit most often)."]
        by = defaultdict(list)
        for x in sorted(p.recommendations, key=lambda x: -x.score):
            by[x.kind].append(x)
        for kind in PLAN_NAMES:
            if by.get(kind):
                out.append(f"\n**{PLAN_NAMES[kind]}**")
                out += [f"- **{x.title}.** {x.detail}" for x in by[kind][:8]]
        if not p.recommendations:
            out.append("\nNo suggestions: every settlement has a station, no rush hour stands out and no station "
                       "breaks the PM10 limit.")
        if p.notes:
            out.append("\n" + "\n\n".join(p.notes))
        charts = [bar("Strongest suggestions", [{"label": x.title, "value": round(x.score, 2),
                                                 "note": PLAN_NAMES.get(x.kind, x.kind)}
                                                for x in sorted(p.recommendations, key=lambda x: -x.score)[:12]], "score")]
        bikes = [x for x in by.get("new_bike_station", []) if x.evidence.get("streets")]
        if bikes:
            charts.append(bar("Settlements without a bike station, by named streets",
                              [{"label": x.title.replace("Bike docking station in ", ""), "value": x.evidence.get("streets", 0)}
                               for x in bikes], "streets"))
        peaks = by.get("peak_hour", [])
        if peaks:
            charts.append(bar("Busiest hour against the average hour (weekdays)",
                              [{"label": x.title.split(" (")[0].replace("Rush-hour measures at ", ""),
                                "value": x.evidence.get("peak_vs_mean"), "note": f"peak at {x.evidence.get('peak_hour', 0):02d}:00"}
                               for x in peaks], "× the average hour"))
        clean = by.get("clean_air", [])
        if clean:
            charts.append(bar("Days over the EU PM10 limit", [
                {"label": x.title.replace("Clean-air measures around ", ""), "value": x.evidence.get("days_over"),
                 "note": f"of {x.evidence.get('days')} days"} for x in clean], "days"))
        return "\n".join(out), charts

    @staticmethod
    def _findings(r: Report, kinds, skip: str = "") -> str:
        items = [i for i in r.insights if i.kind in kinds and not (skip and skip in i.title)]
        return ("\n\n**What else stands out**\n" + "\n".join(f"- **{i.title}.** {i.detail}" for i in items[:6])) if items else ""
