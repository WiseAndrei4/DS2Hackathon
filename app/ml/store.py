"""Trained models on disk (MODEL_DIR), written by scripts/train.py.

The server only loads what is here; it never fits a model unless
ML_AUTO_TRAIN=true. A file is reloaded when it changes, so retraining
takes effect without a restart.
"""
from __future__ import annotations

import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

FORECAST = "forecast_{feed}.joblib"
SITES = "bike_sites.joblib"
SI_LINK = "si_traffic_air_link.joblib"


class ModelStore:
    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self._cache: dict[str, tuple[float, dict]] = {}
        self._lock = threading.Lock()

    def path(self, name: str) -> Path:
        return self.dir / name

    def save(self, name: str, payload: dict[str, Any]) -> Path:
        import joblib
        import xgboost

        self.dir.mkdir(parents=True, exist_ok=True)
        payload = {**payload, "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "xgboost_version": xgboost.__version__}
        p = self.path(name)
        tmp = p.with_suffix(".tmp")
        joblib.dump(payload, tmp)
        os.replace(tmp, p)  # a running server never reads a half-written file
        return p

    def load(self, name: str) -> dict | None:
        p = self.path(name)
        try:
            mtime = p.stat().st_mtime
        except FileNotFoundError:
            return None
        with self._lock:
            hit = self._cache.get(name)
            if hit and hit[0] == mtime:
                return hit[1]
        import joblib

        try:
            payload = joblib.load(p)
        except Exception as e:  # corrupt or made by an incompatible version
            log.warning("cannot load model %s: %s", p, e)
            return None
        with self._lock:
            self._cache[name] = (mtime, payload)
        log.info("loaded model %s (trained %s)", p, payload.get("saved_at"))
        return payload
