"""Turns raw transferred bytes into a pandas DataFrame.

Pilot data can arrive as CSV (any delimiter, decimal commas), JSON records,
nested JSON (`{"data": [...]}`), JSON-LD (`@graph`), GeoJSON, NDJSON, Excel
or Parquet. We detect the format from content type, filename, then content.
"""
from __future__ import annotations

import csv
import io
import json

import pandas as pd

from app.sources.base import RawData


class UnsupportedFormat(ValueError):
    pass


def _decode(b: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1250", "cp1253", "latin-1"):  # cp1250: SI/RO, cp1253: GR
        try:
            return b.decode(enc)
        except UnicodeDecodeError:
            continue
    return b.decode("utf-8", errors="replace")


def _read_csv(text: str) -> pd.DataFrame:
    sample = text[:20000]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        sep = dialect.delimiter
    except csv.Error:
        sep = ","
    # Decimal comma is common when ';' is the separator (EU exports).
    decimal = "," if sep == ";" else "."
    return pd.read_csv(io.StringIO(text), sep=sep, decimal=decimal, low_memory=False)


def _largest_record_list(obj) -> list | None:
    """Find the most plausible list of records inside a nested JSON document."""
    best: list | None = None
    stack = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, list):
            if cur and all(isinstance(x, dict) for x in cur[:50]) and (best is None or len(cur) > len(best)):
                best = cur
            stack.extend(x for x in cur[:50] if isinstance(x, (dict, list)))
        elif isinstance(cur, dict):
            stack.extend(v for v in cur.values() if isinstance(v, (dict, list)))
    return best


def _read_json(text: str) -> pd.DataFrame:
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        # NDJSON
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        return pd.json_normalize(rows)

    if isinstance(obj, dict) and obj.get("type") == "FeatureCollection":
        rows = []
        for f in obj.get("features", []):
            row = dict(f.get("properties") or {})
            geom = f.get("geometry") or {}
            if geom.get("type") == "Point":
                row["longitude"], row["latitude"] = geom["coordinates"][:2]
            rows.append(row)
        return pd.DataFrame(rows)
    if isinstance(obj, dict) and "@graph" in obj:
        return pd.json_normalize(obj["@graph"])
    if isinstance(obj, list):
        return pd.json_normalize(obj)
    records = _largest_record_list(obj)
    if records is not None:
        return pd.json_normalize(records)
    return pd.json_normalize(obj)


def to_dataframe(raw: RawData, max_rows: int | None = None) -> pd.DataFrame:
    mt = (raw.media_type or "").lower()
    name = (raw.filename or "").lower()
    b = raw.content

    if "parquet" in mt or name.endswith(".parquet") or b[:4] == b"PAR1":
        df = pd.read_parquet(io.BytesIO(b))
    elif "spreadsheet" in mt or "excel" in mt or name.endswith((".xlsx", ".xls")) or b[:2] == b"PK":
        df = pd.read_excel(io.BytesIO(b))
    else:
        text = _decode(b)
        head = text.lstrip()[:1]
        if "xml" in mt or name.endswith(".xml") or head == "<":
            df = pd.read_xml(io.StringIO(text))
        elif "json" in mt or name.endswith((".json", ".jsonl", ".ndjson", ".geojson")) or head in "[{":
            df = _read_json(text)
        elif "csv" in mt or "text" in mt or name.endswith((".csv", ".tsv", ".txt")) or text:
            df = _read_csv(text)
        else:
            raise UnsupportedFormat(f"cannot parse media type {mt!r}")

    if max_rows and len(df) > max_rows:
        df = df.sample(max_rows, random_state=0).sort_index()
    return df
