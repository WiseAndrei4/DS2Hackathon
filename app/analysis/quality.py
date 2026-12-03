"""Data quality checks, with a 0-100 score."""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.models import ColumnProfile, QualityIssue

# Plausible physical ranges, keyed by substrings of normalized column names.
PLAUSIBLE = {
    "temp": (-60, 60),
    "humidity": (0, 100),
    "moisture": (0, 100),
    "pm10": (0, 1000),
    "pm2": (0, 1000),
    "no2": (0, 2000),
    "o3": (0, 1000),
    "co2": (0, 10000),
    "rain": (0, 500),
    "precip": (0, 500),
    "wind": (0, 120),
    "ph": (0, 14),
    "pct": (0, 100),
    "percent": (0, 100),
}

WEIGHT = {"info": 0.5, "warning": 3, "critical": 10}


def check(df: pd.DataFrame, prof: list[ColumnProfile], optional: set[str] | frozenset = frozenset(),
          snapshot: bool = False, explained: set[str] | frozenset = frozenset()) -> tuple[float, list[QualityIssue]]:
    """`optional`: columns that are sparse by design (e.g. sub-zones only some car
    parks have); they are reported once, not penalised. `snapshot`: a live
    snapshot, so its timestamps are "last seen" values, not a time series.
    `explained`: columns whose gaps a domain check already reports once."""
    issues: list[QualityIssue] = []
    n = len(df)
    if n == 0:
        return 0.0, [QualityIssue(severity="critical", check="empty", message="Dataset has no rows")]

    dups = int(df.duplicated().sum())
    if dups:
        issues.append(QualityIssue(severity="warning" if dups / n < 0.05 else "critical", check="duplicates",
                                   message=f"{dups} duplicate rows ({100*dups/n:.1f}%)", affected_rows=dups))

    opt = [p for p in prof if p.name in optional]
    if opt:
        filled = int(df[[p.name for p in opt]].notna().any(axis=1).sum())
        issues.append(QualityIssue(severity="info", check="optional_fields", message=(
            f"{len(opt)} optional fields ({', '.join(p.label for p in opt[:4])}{'...' if len(opt) > 4 else ''}) "
            f"are only filled for {filled} of {n} records. That is expected, not an error.")))

    for p in prof:
        s = df[p.name]
        if p.name in optional:
            continue
        if p.name in explained:
            pass
        elif p.missing_pct >= 50:
            issues.append(QualityIssue(severity="critical", check="missing", column=p.name,
                                       message=f"'{p.label}' is {p.missing_pct:.0f}% empty", affected_rows=int(s.isna().sum())))
        elif p.missing_pct >= 5:
            issues.append(QualityIssue(severity="warning", check="missing", column=p.name,
                                       message=f"'{p.label}' has {p.missing_pct:.1f}% missing values", affected_rows=int(s.isna().sum())))
        elif p.missing_pct > 0:
            issues.append(QualityIssue(severity="info", check="missing", column=p.name,
                                       message=f"'{p.label}' has a few missing values ({p.missing_pct:.1f}%)", affected_rows=int(s.isna().sum())))

        if p.unique == 1 and n > 1 and p.name not in explained:
            issues.append(QualityIssue(severity="info", check="constant", column=p.name,
                                       message=f"'{p.label}' has the same value in every row"))

        if p.semantic_type == "numeric":
            x = s.dropna()
            for key, (lo, hi) in PLAUSIBLE.items():
                if key in p.name:
                    bad = int(((x < lo) | (x > hi)).sum())
                    if bad:
                        issues.append(QualityIssue(severity="warning", check="range", column=p.name,
                                                   message=f"{bad} values of '{p.label}' are outside the plausible range {lo}..{hi}",
                                                   affected_rows=bad))
                    break
            if len(x) > 10:
                q1, q3 = np.percentile(x, [25, 75])
                iqr = q3 - q1
                if iqr > 0:
                    out = int(((x < q1 - 3 * iqr) | (x > q3 + 3 * iqr)).sum())
                    if out:
                        issues.append(QualityIssue(severity="info", check="outliers", column=p.name,
                                                   message=f"{out} extreme values in '{p.label}'", affected_rows=out))

        if p.semantic_type == "timestamp":
            ts = s.dropna()
            future = int((ts > pd.Timestamp.now(tz=ts.dt.tz) + pd.Timedelta(days=1)).sum())
            if future:
                issues.append(QualityIssue(severity="warning", check="future_dates", column=p.name,
                                           message=f"{future} timestamps are in the future", affected_rows=future))
            d = ts.sort_values().diff().dropna()
            if len(d) > 5 and not snapshot:
                med = d.median()
                gaps = int((d > med * 5).sum()) if med > pd.Timedelta(0) else 0
                if gaps:
                    issues.append(QualityIssue(severity="info", check="time_gaps", column=p.name,
                                               message=f"{gaps} gaps in the time series (longer than 5x the usual interval of {med})",
                                               affected_rows=gaps))
                dup_ts = int(ts.duplicated().sum())
                if dup_ts and not any(q.semantic_type in ("categorical", "identifier") for q in prof):
                    issues.append(QualityIssue(severity="info", check="duplicate_timestamps", column=p.name,
                                               message=f"{dup_ts} repeated timestamps", affected_rows=dup_ts))

    penalty = sum(WEIGHT[i.severity] for i in issues)
    score = max(0.0, 100.0 - penalty)
    order = {"critical": 0, "warning": 1, "info": 2}
    issues.sort(key=lambda i: order[i.severity])
    return round(score, 1), issues
