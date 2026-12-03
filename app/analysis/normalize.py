"""Data normalization: make raw pilot data consistent before analysis.

Every change is recorded as a NormalizationStep so the person sees what the
agent did to their data.
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

from app.models import NormalizationStep

# Units we recognise in column names: "temp_C", "PM2.5 (µg/m3)", "rain[mm]"
UNIT_PATTERNS = [
    (r"\(([^)]+)\)\s*$", None),
    (r"\[([^\]]+)\]\s*$", None),
    (r"[_\s](c|degc|°c)$", "°C"),
    (r"[_\s](f|degf|°f)$", "°F"),
    (r"[_\s](mm)$", "mm"),
    (r"[_\s](kwh)$", "kWh"),
    (r"[_\s](kw)$", "kW"),
    (r"[_\s](pct|percent|%)$", "%"),
    (r"[_\s](ugm3|ug_m3|µg/m3)$", "µg/m³"),
    (r"[_\s](kmh|km_h)$", "km/h"),
    (r"[_\s](ms|m_s)$", "m/s"),
    (r"[_\s](ha)$", "ha"),
    (r"[_\s](kg)$", "kg"),
    (r"[_\s](eur)$", "EUR"),
]

BOOL_MAP = {"true": True, "false": False, "yes": True, "no": False, "da": True, "nu": False,
            "y": True, "n": False, "1": True, "0": False, "ναι": True, "όχι": False}

NULL_TOKENS = {"", "na", "n/a", "nan", "null", "none", "-", "--", "?", "-999", "-9999", "missing"}


def snake(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name))
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    s = re.sub(r"[^\w]+", "_", s, flags=re.UNICODE).strip("_").lower()
    return re.sub(r"_+", "_", s) or "column"


ACRONYMS = {"pm10": "PM10", "pm2": "PM2", "pm2_5": "PM2.5", "pm25": "PM2.5", "no2": "NO₂", "no": "NO", "o3": "O₃",
            "co2": "CO₂", "co": "CO", "so2": "SO₂", "nh3": "NH₃", "ph": "pH", "id": "ID", "gps": "GPS", "ndvi": "NDVI",
            "eur": "EUR", "kwh": "kWh", "uv": "UV", "eu": "EU"}


def human_label(name: str) -> str:
    s = snake(name)
    if s in ACRONYMS:
        return ACRONYMS[s]
    words = s.split("_")
    out = [ACRONYMS.get(w, w) for w in words]
    if out and out[0] == words[0]:
        out[0] = out[0].capitalize()
    return " ".join(out)


def extract_unit(name: str) -> tuple[str, str | None]:
    raw = str(name).strip()
    for pat, unit in UNIT_PATTERNS:
        m = re.search(pat, raw, flags=re.IGNORECASE)
        if m:
            return raw[: m.start()].strip(" _"), unit or m.group(1).strip()
    return raw, None


# Columns whose name says "code" may mix numbers and letters ("850", "13BEO").
ID_HINT = re.compile(r"(^|_)(id|code|key|label|number|nr|no|plate|name|ref)$", re.I)


def _try_numeric(s: pd.Series, name: str = "") -> pd.Series | None:
    if s.dtype != object and not pd.api.types.is_string_dtype(s):
        return None
    txt = s.dropna().astype(str).str.strip()
    if txt.empty:
        return None
    # "1.234,5" -> 1234.5 ; "1,234.5" -> 1234.5 ; "12,5" -> 12.5 ; "45%" -> 45
    cleaned = txt.str.replace(r"[%\s ]", "", regex=True)
    # Is ',' a thousands separator for this column? Only if every comma is
    # followed by exactly 3 digits ("1,234", "12,000.5"). Otherwise it's a
    # decimal comma ("12,5"). Decided per column, not per value.
    has_comma = cleaned.str.contains(",", regex=False)
    thousands = has_comma.any() and cleaned[has_comma].str.match(r"^-?\d{1,3}(,\d{3})+(\.\d+)?$").all()
    if thousands:
        euro = pd.Series(False, index=cleaned.index)
    else:
        euro = cleaned.str.match(r"^-?\d{1,3}(\.\d{3})*(,\d+)?$|^-?\d+,\d+$")
    cleaned = cleaned.where(~euro, cleaned.str.replace(".", "", regex=False).str.replace(",", ".", regex=False))
    cleaned = cleaned.str.replace(",", "", regex=False)
    num = pd.to_numeric(cleaned, errors="coerce")
    if ID_HINT.search(name) and num.isna().any() and txt[num.isna()].str.contains(r"[A-Za-z]").any():
        return None  # an identifier with some alphanumeric codes: parsing would lose them
    if num.notna().mean() >= 0.9:
        out = pd.to_numeric(
            s.astype(str).str.strip().str.replace(r"[%\s ]", "", regex=True), errors="coerce"
        )
        out.loc[num.index] = num
        return out.astype(float)
    return None


def _try_datetime(s: pd.Series, name: str) -> pd.Series | None:
    if pd.api.types.is_datetime64_any_dtype(s):
        return None
    hint = re.search(r"date|time|timestamp|datum|data|ημερομηνία|ts$|day|month|year", name, re.I)
    if pd.api.types.is_numeric_dtype(s):
        # epoch seconds / ms, only when the name suggests time
        if hint and s.dropna().between(1e9, 2e12).mean() > 0.9:
            unit = "ms" if s.dropna().median() > 1e11 else "s"
            return pd.to_datetime(s, unit=unit, errors="coerce")
        return None
    txt = s.dropna().astype(str)
    if txt.empty or not (hint or txt.str.match(r"^\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}").mean() > 0.8):
        return None
    # "01/04/2026": day-first or month-first? Decide from values that are
    # unambiguous (a part > 12); with no evidence, default to day-first,
    # the usual order in Greece, Slovenia and Romania.
    parts = txt.str.extract(r"^(\d{1,2})[-/.](\d{1,2})[-/.]\d{2,4}")
    dayfirst = True
    if txt.str.match(r"^\d{4}[-/.]").mean() > 0.5:  # ISO-like year-first: never swap
        dayfirst = False
    elif parts[0].notna().any():
        a, b = parts[0].astype(float), parts[1].astype(float)
        if (b > 12).sum() > (a > 12).sum():
            dayfirst = False
    for df_ in (dayfirst, not dayfirst):
        try:
            dt = pd.to_datetime(s, errors="coerce", dayfirst=df_, format="mixed")
        except ValueError:  # offsets that change with summer time (+03:00 / +02:00): one UTC axis
            dt = pd.to_datetime(s, errors="coerce", dayfirst=df_, format="mixed", utc=True)
        if dt.notna().mean() >= 0.9 * s.notna().mean():
            return dt
    return None


def normalize(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str | None], list[NormalizationStep]]:
    """Returns (normalized_df, units_by_column, steps)."""
    steps: list[NormalizationStep] = []
    df = df.copy()
    units: dict[str, str | None] = {}

    # 1. Column names: strip units, snake_case, de-duplicate
    new_cols, seen = [], {}
    for c in df.columns:
        base, unit = extract_unit(c)
        n = snake(base)
        if n in seen:
            seen[n] += 1
            n = f"{n}_{seen[n]}"
        else:
            seen[n] = 0
        if n != c:
            steps.append(NormalizationStep(column=n, action="rename", detail=f"'{c}' -> '{n}'"))
        if unit:
            steps.append(NormalizationStep(column=n, action="unit", detail=f"unit '{unit}' taken from column name"))
        units[n] = unit
        new_cols.append(n)
    df.columns = new_cols

    # 2. Drop fully empty columns / rows
    empty = [c for c in df.columns if df[c].isna().all()]
    if empty:
        df = df.drop(columns=empty)
        for c in empty:
            steps.append(NormalizationStep(column=c, action="drop", detail="column is completely empty"))
    before = len(df)
    df = df.dropna(how="all")
    if len(df) < before:
        steps.append(NormalizationStep(column="*", action="drop_rows", detail=f"{before - len(df)} empty rows removed"))

    # 3. Per-column type repair
    for c in df.columns:
        s = df[c]
        if s.dtype == object or pd.api.types.is_string_dtype(s):
            stripped = s.map(lambda v: v.strip() if isinstance(v, str) else v)
            nulls = stripped.map(lambda v: isinstance(v, str) and v.lower() in NULL_TOKENS)
            if nulls.any():
                stripped = stripped.mask(nulls, np.nan)
                steps.append(NormalizationStep(column=c, action="nulls", detail=f"{int(nulls.sum())} placeholder values (e.g. 'N/A', '-999') set to missing"))
            s = stripped
            low = s.dropna().astype(str).str.lower()
            if len(low) and low.isin(BOOL_MAP.keys()).all() and low.nunique() <= 2:
                df[c] = s.map(lambda v: BOOL_MAP.get(str(v).lower()) if pd.notna(v) else None)
                steps.append(NormalizationStep(column=c, action="boolean", detail="yes/no style values converted to true/false"))
                continue
            df[c] = s

        dt = _try_datetime(df[c], c)
        if dt is not None:
            df[c] = dt
            steps.append(NormalizationStep(column=c, action="datetime", detail="parsed as date/time"))
            continue
        num = _try_numeric(df[c], c)
        if num is not None:
            df[c] = num
            steps.append(NormalizationStep(column=c, action="numeric", detail="text numbers parsed (decimal commas, thousands separators, %)"))
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            sentinel = df[c].isin([-999, -9999, 9999, -99999])
            if sentinel.any() and sentinel.mean() < 0.2:
                df.loc[sentinel, c] = np.nan
                steps.append(NormalizationStep(column=c, action="nulls", detail=f"{int(sentinel.sum())} sentinel values (-999/9999) set to missing"))

        # Unify categorical spelling: "Ljubljana", "ljubljana ", "LJUBLJANA"
        if df[c].dtype == object or pd.api.types.is_string_dtype(df[c]):
            vals = df[c].dropna().astype(str)
            if 0 < vals.nunique() <= 200:
                canon = vals.groupby(vals.str.casefold()).agg(lambda x: x.value_counts().index[0])
                mapped = df[c].map(lambda v: canon.get(str(v).casefold(), v) if pd.notna(v) else v)
                changed = int((mapped != df[c]).sum() - (mapped.isna() & df[c].isna()).sum())
                if changed:
                    df[c] = mapped
                    steps.append(NormalizationStep(column=c, action="categories", detail=f"{changed} values unified to a single spelling"))

    # 4. Sort by the first timestamp column, so time-based analysis works
    ts = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    if ts:
        df = df.sort_values(ts[0]).reset_index(drop=True)
    return df, units, steps
