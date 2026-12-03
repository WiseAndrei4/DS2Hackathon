"""Column profiling and semantic type inference."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from app.analysis.normalize import human_label
from app.models import ColumnProfile


def _jsonable(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if np.isnan(v) else round(float(v), 4)
    if isinstance(v, (pd.Timestamp,)):
        return v.isoformat()
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if v is pd.NaT or (isinstance(v, float) and np.isnan(v)):
        return None
    return v


def semantic_type(name: str, s: pd.Series) -> str:
    n = name.lower()
    if pd.api.types.is_bool_dtype(s) or set(s.dropna().unique()) <= {True, False} and s.notna().any():
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "timestamp"
    if pd.api.types.is_numeric_dtype(s):
        if re.search(r"(^|_)(lat|latitude)$", n) and s.dropna().between(-90, 90).all():
            return "geo_lat"
        if re.search(r"(^|_)(lon|lng|long|longitude)$", n) and s.dropna().between(-180, 180).all():
            return "geo_lon"
        if re.search(r"(^|_)(id|code|key)$", n) and s.nunique() > 0.9 * s.notna().sum():
            return "identifier"
        return "numeric"
    nun = s.nunique(dropna=True)
    nn = max(s.notna().sum(), 1)
    if re.search(r"(^|_)(id|uuid|code|key)$", n) or (nun > 0.95 * nn and nn > 20):
        avg_len = s.dropna().astype(str).str.len().mean()
        return "text" if avg_len and avg_len > 40 else "identifier"
    if nun <= max(30, 0.05 * nn):
        return "categorical"
    return "text"


def profile(df: pd.DataFrame, units: dict[str, str | None]) -> list[ColumnProfile]:
    out = []
    n = max(len(df), 1)
    for c in df.columns:
        s = df[c]
        st = semantic_type(c, s)
        stats: dict = {}
        if st in ("numeric", "geo_lat", "geo_lon"):
            d = s.describe()
            stats = {k: _jsonable(d.get(k)) for k in ("mean", "std", "min", "25%", "50%", "75%", "max")}
        elif st == "timestamp":
            stats = {"min": _jsonable(s.min()), "max": _jsonable(s.max())}
            diffs = s.dropna().diff().dropna()
            if len(diffs):
                stats["typical_interval"] = str(diffs.median())
        elif st in ("categorical", "boolean"):
            vc = s.value_counts(dropna=True).head(10)
            stats = {"top": {str(k): int(v) for k, v in vc.items()}}
        out.append(
            ColumnProfile(
                name=c,
                label=human_label(c),
                dtype=str(s.dtype),
                semantic_type=st,
                unit=units.get(c),
                missing_pct=round(100 * s.isna().sum() / n, 2),
                unique=int(s.nunique(dropna=True)),
                stats=stats,
                examples=[_jsonable(v) for v in s.dropna().unique()[:3]],
            )
        )
    return out
