"""ML-driven insight extraction.

- Multivariate anomaly detection (Isolation Forest on standardized numerics)
- Trend detection per numeric series over time (linear fit + Spearman rho)
- Correlations between measures (Spearman, robust to outliers/non-linearity)
- Daily / weekly seasonality strength
- Segment differences (which category has notably higher/lower values)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler

from app.analysis.profiler import _jsonable
from app.models import ColumnProfile, Insight


def fmt(v: float) -> str:
    """Human-friendly number: 12,345 / 27.8 / 0.042."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    a = abs(v)
    if a >= 1000:
        return f"{v:,.0f}"
    if a >= 10:
        return f"{v:.1f}"
    return f"{v:.3g}"


def _cols(prof: list[ColumnProfile], *types: str) -> list[str]:
    return [p.name for p in prof if p.semantic_type in types]


def _label(prof: list[ColumnProfile], name: str) -> str:
    p = next((p for p in prof if p.name == name), None)
    if not p:
        return name
    return f"{p.label} ({p.unit})" if p.unit else p.label


def detect_anomalies(df: pd.DataFrame, prof: list[ColumnProfile], contamination: float = 0.02,
                     limit: int = 50) -> tuple[list[dict], list[Insight]]:
    num = [c for c in _cols(prof, "numeric") if df[c].notna().mean() > 0.5 and df[c].nunique() > 2]
    if not num or len(df) < 30:
        return [], []
    X = SimpleImputer(strategy="median").fit_transform(df[num])
    X = RobustScaler().fit_transform(X)
    model = IsolationForest(n_estimators=200, contamination=contamination, random_state=0)
    labels = model.fit_predict(X)
    scores = -model.score_samples(X)
    idx = np.where(labels == -1)[0]
    idx = idx[np.argsort(-scores[idx])][:limit]

    med = np.median(X, axis=0)
    rows = []
    driver_counts: dict[str, int] = {}
    for i in idx:
        dev = np.abs(X[i] - med)
        top = [num[j] for j in np.argsort(-dev)[:2]]
        for t in top:
            driver_counts[t] = driver_counts.get(t, 0) + 1
        row = {k: _jsonable(v) for k, v in df.iloc[i].items()}
        row["_row"] = int(i)
        row["_anomaly_score"] = round(float(scores[i]), 3)
        row["_drivers"] = top
        rows.append(row)

    insights = []
    if len(idx):
        main = sorted(driver_counts, key=driver_counts.get, reverse=True)[:3]
        insights.append(Insight(
            kind="anomaly",
            title=f"{len(np.where(labels == -1)[0])} unusual records detected",
            detail="Records that don't look like the rest, mostly because of "
                   + ", ".join(_label(prof, m) for m in main) + ".",
            columns=main, score=0.8,
        ))
    return rows, insights


def trends(df: pd.DataFrame, prof: list[ColumnProfile]) -> list[Insight]:
    ts_cols = _cols(prof, "timestamp")
    if not ts_cols:
        return []
    t = ts_cols[0]
    out = []
    base = df[df[t].notna()]
    if len(base) < 10:
        return []
    days = (base[t] - base[t].min()).dt.total_seconds() / 86400.0
    span = float(days.max()) or 1.0
    for c in _cols(prof, "numeric"):
        y = base[c]
        m = y.notna()
        if m.sum() < 10 or y[m].std() == 0:
            continue
        rho = pd.Series(days[m].values).corr(pd.Series(y[m].values), method="spearman")
        if np.isnan(rho) or abs(rho) < 0.3:
            continue
        slope = np.polyfit(days[m], y[m], 1)[0]
        total_change = slope * span
        mean = y[m].mean()
        rel = f" ({100*total_change/abs(mean):+.0f}% of its average)" if mean else ""
        direction = "rising" if slope > 0 else "falling"
        out.append(Insight(
            kind="trend",
            title=f"{_label(prof, c)} is {direction}",
            detail=f"Over {span:.0f} days it changed by about {"+" if total_change > 0 else ""}{fmt(total_change)}{rel}; trend strength {abs(rho):.2f} (0-1).",
            columns=[t, c], score=min(1.0, abs(rho)),
        ))
    return out


def seasonality(df: pd.DataFrame, prof: list[ColumnProfile]) -> list[Insight]:
    ts_cols = _cols(prof, "timestamp")
    if not ts_cols:
        return []
    t = ts_cols[0]
    out = []
    span = df[t].max() - df[t].min()
    for c in _cols(prof, "numeric"):
        if df[c].notna().sum() < 48 or df[c].std() == 0:
            continue
        total_var = df[c].var()
        for period, key, need in (("time of day", df[t].dt.hour, pd.Timedelta(days=2)),
                                  ("day of week", df[t].dt.day_of_week, pd.Timedelta(days=14)),
                                  ("month", df[t].dt.month, pd.Timedelta(days=400))):
            if span < need or key.nunique() < 3:
                continue
            means = df.groupby(key)[c].mean()
            explained = means.var() / total_var if total_var else 0
            if explained > 0.25:
                hi, lo = means.idxmax(), means.idxmin()
                fmt_k = (lambda k: f"{int(k):02d}:00") if period == "time of day" else (
                    lambda k: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][int(k)]) if period == "day of week" else (
                    lambda k: ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][int(k) - 1])
                out.append(Insight(
                    kind="seasonality",
                    title=f"{_label(prof, c)} follows a {period} pattern",
                    detail=f"Highest around {fmt_k(hi)} (avg {fmt(means.max())}), lowest around {fmt_k(lo)} (avg {fmt(means.min())}).",
                    columns=[t, c], score=min(1.0, float(explained)),
                ))
                break
    return out


def correlations(df: pd.DataFrame, prof: list[ColumnProfile], top: int = 5) -> list[Insight]:
    skip = set(df.attrs.get("no_correlation", ())) | set(df.attrs.get("optional", ()))
    num = [c for c in _cols(prof, "numeric") if df[c].nunique() > 2 and c not in skip]
    if len(num) < 2 or len(df) < 15:  # too few records for a correlation to mean anything
        return []
    corr = df[num].corr(method="spearman")
    pairs = []
    for i, a in enumerate(num):
        for b in num[i + 1:]:
            r = corr.loc[a, b]
            if not np.isnan(r) and 0.5 <= abs(r) < 0.999:
                pairs.append((abs(r), r, a, b))
    out = []
    for _, r, a, b in sorted(pairs, reverse=True)[:top]:
        rel = "rise together" if r > 0 else "move in opposite directions"
        out.append(Insight(
            kind="correlation",
            title=f"{_label(prof, a)} and {_label(prof, b)} {rel}",
            detail=f"Rank correlation {r:+.2f}. This is an association, not proof of cause.",
            columns=[a, b], score=float(abs(r)) * 0.8,
        ))
    return out


def segments(df: pd.DataFrame, prof: list[ColumnProfile], top: int = 4) -> list[Insight]:
    skip = set(df.attrs.get("no_segment", ()))
    cats = [c for c in _cols(prof, "categorical") if 2 <= df[c].nunique() <= 30 and c not in skip]
    nums = _cols(prof, "numeric")
    out = []
    for g in cats:
        for c in nums:
            grp = df.groupby(g)[c].agg(["mean", "count"])
            grp = grp[grp["count"] >= 5]
            if len(grp) < 2:
                continue
            overall, sd = df[c].mean(), df[c].std()
            if not sd:
                continue
            z = (grp["mean"] - overall) / sd
            k = z.abs().idxmax()
            if abs(z[k]) >= 0.8:
                word = "higher" if z[k] > 0 else "lower"
                out.append(Insight(
                    kind="segment",
                    title=f"{g.replace('_', ' ').capitalize()} '{k}' has {word} {_label(prof, c)}",
                    detail=f"Average {fmt(grp.loc[k, 'mean'])} vs {fmt(overall)} overall ({z[k]:+.1f} standard deviations).",
                    columns=[g, c], score=min(1.0, abs(float(z[k])) / 2),
                ))
    return sorted(out, key=lambda i: -i.score)[:top]


def extract(df: pd.DataFrame, prof: list[ColumnProfile], contamination: float,
            extra: list[Insight] | None = None) -> tuple[list[Insight], list[dict]]:
    """`extra`: domain insights. On a live snapshot the timestamps are "last
    seen" values, not a time axis, so trend and seasonality are skipped."""
    anomalies, a_ins = detect_anomalies(df, prof, contamination)
    timeline = [] if df.attrs.get("snapshot") else trends(df, prof) + seasonality(df, prof)
    given = {i.kind for i in extra or []}  # a domain finding of the same kind says it better
    timeline = [i for i in timeline if i.kind not in given]
    ins = (extra or []) + a_ins + timeline + correlations(df, prof) + segments(df, prof)
    ins.sort(key=lambda i: -i.score)
    return ins, anomalies
