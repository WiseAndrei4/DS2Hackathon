"""Short-term forecasts with gradient-boosted trees (XGBoost).

One model per horizon (15, 30, 60 min) predicts the *change* of a value
(bikes at a station, occupancy of a car park, bus speed in an area) from:

- the value now and how it moved over the last 15/30/60 min (lags),
- time of day and day of week (cyclic), weekend flag,
- what the series is (station / car park / area as a category) and its
  static traits (capacity, distance to the centre),
- feed-specific signals at that moment (cars in/out over the last 15 min...).

Validation is honest for time series: the model trains on the earlier 80% of
the history and is scored on the later 20%, against the "no change" baseline
(persistence), which is hard to beat at short horizons. If the model does not
beat it, the baseline is used and the model card says so.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from app.analysis.domain import LOCAL_TZ
from app.ml.geo import CENTER, dist_m

log = logging.getLogger(__name__)

HORIZONS = (15, 30, 60)
LAGS = (15, 30, 60)
T = "snapshot_at"
MIN_ROWS = 30           # supervised rows needed to train a horizon (settings.ml_min_rows)
MIN_TEST = 8            # held-out rows needed to measure the error
MIN_SKILL = 0.02        # model must cut the baseline error by 2% to be used
N_JOBS = min(4, os.cpu_count() or 2)  # threads per fit (more threads, little extra memory)


@dataclass
class Spec:
    feed: str
    entity: str                      # column naming the series
    y: str                           # value to forecast
    label: str                       # human name of y
    unit: str
    lo: float = 0.0
    cap: str | None = None           # per-row upper bound column
    hi: float | None = None          # fixed upper bound
    static: list[str] = field(default_factory=list)
    exog: list[str] = field(default_factory=list)
    horizons: tuple[int, ...] = HORIZONS  # minutes ahead (hourly feeds forecast hours ahead)
    lags: tuple[int, ...] = LAGS          # minutes back
    per_series_latest: int = 0            # >0: forecast each series from its own newest row if within this
                                          # many minutes of the newest overall (sensors that report unevenly)


def hlabel(minutes: int) -> str:
    """15 -> '15 min', 60 -> '1 h', 1440 -> '24 h'."""
    return f"{minutes // 60} h" if minutes >= 60 and minutes % 60 == 0 else f"{minutes} min"


@dataclass
class HorizonModel:
    horizon: int
    method: str                      # "xgboost" | "persistence"
    train_rows: int = 0
    test_rows: int = 0
    mae: float | None = None         # error of what is used (model or baseline)
    baseline_mae: float | None = None
    model_mae: float | None = None
    skill: float | None = None       # 1 - model_mae / baseline_mae
    top_features: list[str] = field(default_factory=list)
    note: str = ""
    model: object = None


def _poll_step(panel: pd.DataFrame) -> pd.Timedelta:
    ts = pd.Series(panel[T].drop_duplicates().sort_values())
    step = ts.diff().median() if len(ts) > 2 else pd.Timedelta(minutes=5)
    return step if pd.notna(step) and step > pd.Timedelta(0) else pd.Timedelta(minutes=5)


def _at_offset(panel: pd.DataFrame, spec: Spec, minutes: int, tol: pd.Timedelta, name: str) -> pd.Series:
    """Value of y for the same series `minutes` from each row (negative = past)."""
    left = panel[[T, spec.entity]].reset_index().sort_values(T)
    right = panel[[T, spec.entity, spec.y]].rename(columns={spec.y: name})
    right["_key"] = right[T] - pd.Timedelta(minutes=minutes)
    right = right.drop(columns=T).dropna(subset=[name]).sort_values("_key")
    m = pd.merge_asof(left, right, left_on=T, right_on="_key", by=spec.entity, direction="nearest", tolerance=tol)
    return m.set_index("index")[name].reindex(panel.index)


def features(panel: pd.DataFrame, spec: Spec, categories: list) -> pd.DataFrame:
    """Feature matrix for every row of the panel (one row = one series at one snapshot)."""
    tol = max(_poll_step(panel) * 0.6, pd.Timedelta(minutes=2))
    X = pd.DataFrame(index=panel.index)
    X["now"] = panel[spec.y]
    for lag in spec.lags:
        X[f"change_last_{lag}min"] = panel[spec.y] - _at_offset(panel, spec, -lag, tol, f"lag{lag}")
    local = panel[T].dt.tz_convert(LOCAL_TZ)
    hour = local.dt.hour + local.dt.minute / 60
    X["hour_sin"], X["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    dow = local.dt.day_of_week
    X["dow_sin"], X["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    X["weekend"] = (dow >= 5).astype(int)
    if spec.cap:
        X["capacity"] = panel[spec.cap]
        X["share_of_capacity"] = panel[spec.y] / panel[spec.cap].replace(0, np.nan)
    if {"latitude", "longitude"} <= set(panel.columns):
        X["km_from_centre"] = dist_m(panel["latitude"], panel["longitude"], *CENTER) / 1000
    for c in spec.static + spec.exog:
        if c in panel:
            X[c] = pd.to_numeric(panel[c], errors="coerce")
    X["series"] = pd.Categorical(panel[spec.entity].astype(str), categories=categories)
    return X


def _bounds(pred: np.ndarray, X: pd.DataFrame, spec: Spec) -> np.ndarray:
    hi = X["capacity"].to_numpy(dtype=float) if spec.cap and "capacity" in X else (
        np.full(len(pred), spec.hi if spec.hi is not None else np.inf))
    return np.clip(pred, spec.lo, np.where(np.isnan(hi), np.inf, hi))


def _new_model(n_rows: int):
    from xgboost import XGBRegressor

    return XGBRegressor(
        n_estimators=300 if n_rows > 2000 else 150, max_depth=4 if n_rows > 2000 else 3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=3, reg_lambda=2.0,
        tree_method="hist", enable_categorical=True, max_cat_to_onehot=1, n_jobs=N_JOBS, random_state=0)


def _more_trees(n_rows: int) -> int:
    """Trees added when a model continues training on newer rows."""
    return int(min(150, max(30, n_rows // 100)))


def _continue(model, X: pd.DataFrame, y: pd.Series, n_trees: int):
    """Boost `model` further: its trees are kept and `n_trees` new ones learn from (X, y)."""
    nxt = _new_model(len(X))
    nxt.set_params(n_estimators=n_trees)
    nxt.fit(X, y, xgb_model=model.get_booster())
    return nxt


def _importance(model, cols: list[str], n: int = 4) -> list[str]:
    gain = model.get_booster().get_score(importance_type="total_gain")
    ranked = sorted(gain, key=gain.get, reverse=True)
    return [c for c in ranked if c in cols][:n]


def train_horizon(panel: pd.DataFrame, X: pd.DataFrame, spec: Spec, horizon: int,
                  use: str = "always", min_rows: int = MIN_ROWS) -> HorizonModel:
    """use="always": keep the fitted model even if it does not beat "no change" on the holdout."""
    tol = max(_poll_step(panel) * 0.6, pd.Timedelta(minutes=2))
    future = _at_offset(panel, spec, horizon, tol, "future")
    ok = future.notna() & X["now"].notna()
    Xs, delta, t = X[ok], (future - X["now"])[ok], panel.loc[ok, T]
    hm = HorizonModel(horizon=horizon, method="persistence")
    if len(Xs) < min_rows:
        hm.note = f"needs {min_rows} examples with a known value {hlabel(horizon)} later, has {len(Xs)}"
        return hm

    # time-ordered holdout: train on the past, score on the most recent 20%
    cut = t.quantile(0.8)
    train = t + pd.Timedelta(minutes=horizon) <= cut   # no training target inside the test period
    test = t >= cut
    if train.sum() < min_rows * 0.7 or test.sum() < MIN_TEST:
        if use == "always":  # fit on everything; the error cannot be measured yet
            final = _new_model(len(Xs))
            final.fit(Xs, delta)
            hm.method, hm.model, hm.train_rows = "xgboost", final, len(Xs)
            hm.top_features = _importance(final, list(Xs.columns))
            hm.note = (f"trained on all {len(Xs)} examples; the history is too short to keep a test period "
                       f"for {hlabel(horizon)}, so its error is not measured yet")
            return hm
        hm.note = f"history too short to hold out a test period for {hlabel(horizon)} ({len(Xs)} examples)"
        return hm
    m = _new_model(int(train.sum()))
    m.fit(Xs[train], delta[train])
    now_test = Xs.loc[test, "now"].to_numpy(dtype=float)
    actual = now_test + delta[test].to_numpy(dtype=float)
    pred = _bounds(now_test + m.predict(Xs[test]), Xs[test], spec)
    hm.model_mae = float(np.mean(np.abs(pred - actual)))
    hm.baseline_mae = float(np.mean(np.abs(now_test - actual)))
    hm.train_rows, hm.test_rows = int(train.sum()), int(test.sum())
    hm.skill = 1 - hm.model_mae / hm.baseline_mae if hm.baseline_mae > 0 else 0.0

    if hm.skill >= MIN_SKILL or use == "always":
        # the measured model goes on to learn the rows it did not train on, instead of a second fit from scratch
        rest = ~train
        final = _continue(m, Xs[rest], delta[rest], _more_trees(int(rest.sum()))) if rest.sum() >= MIN_TEST else m
        hm.method, hm.model, hm.mae = "xgboost", final, hm.model_mae
        hm.train_rows = len(Xs)
        hm.top_features = _importance(final, list(Xs.columns))
        hm.note = (f"{100 * hm.skill:.0f}% lower error than assuming no change" if hm.skill >= MIN_SKILL else
                   f"used although, on this short history, 'no change' was as good or better "
                   f"(error {hm.model_mae:.2f} vs {hm.baseline_mae:.2f} {spec.unit}); more history will improve it")
    else:
        hm.mae = hm.baseline_mae
        hm.note = ("the model does not beat 'no change' on recent data yet "
                   f"(error {hm.model_mae:.2f} vs {hm.baseline_mae:.2f} {spec.unit}), so 'no change' is used")
    return hm


def continue_horizon(panel: pd.DataFrame, X: pd.DataFrame, spec: Spec, horizon: int, base: HorizonModel,
                     since: pd.Timestamp, use: str = "always", min_rows: int = MIN_ROWS) -> HorizonModel:
    """Train a saved model further on the examples newer than `since` (its last training).

    Its trees stay; new trees learn the new rows. When there are enough new rows, the
    continued model is scored on the newest 20% of them against the saved model and
    against "no change", and the saved model is kept if continuing made it worse.
    """
    if base.model is None:  # nothing to continue from
        return train_horizon(panel, X, spec, horizon, use, min_rows)
    tol = max(_poll_step(panel) * 0.6, pd.Timedelta(minutes=2))
    future = _at_offset(panel, spec, horizon, tol, "future")
    t_all = panel[T]
    ok = future.notna() & X["now"].notna() & (t_all > since)
    Xs, delta, t = X[ok], (future - X["now"])[ok], t_all[ok]
    if len(Xs) < max(MIN_TEST, min_rows // 3):
        base.note = (f"kept as it was: only {len(Xs)} new examples since its last training "
                     f"({since:%Y-%m-%d %H:%M} UTC)")
        return base
    rounds = f"continued with {len(Xs):,} new examples"
    cut = t.quantile(0.8)
    train = t + pd.Timedelta(minutes=horizon) <= cut
    test = t >= cut
    hm = HorizonModel(horizon=horizon, method="xgboost", train_rows=base.train_rows + len(Xs))
    if train.sum() >= MIN_TEST and test.sum() >= MIN_TEST:
        cand = _continue(base.model, Xs[train], delta[train], _more_trees(int(train.sum())))
        now_test = Xs.loc[test, "now"].to_numpy(dtype=float)
        actual = now_test + delta[test].to_numpy(dtype=float)
        err = lambda m: float(np.mean(np.abs(_bounds(now_test + m.predict(Xs[test]), Xs[test], spec) - actual)))
        cand_mae, base_mae = err(cand), err(base.model)
        hm.baseline_mae = float(np.mean(np.abs(now_test - actual)))
        hm.test_rows = int(test.sum())
        if cand_mae > base_mae and use != "always":
            base.model_mae = base.mae = base_mae
            base.baseline_mae, base.test_rows = hm.baseline_mae, hm.test_rows
            base.skill = 1 - base_mae / hm.baseline_mae if hm.baseline_mae > 0 else 0.0
            base.note = (f"kept as it was: continuing on {len(Xs):,} new examples made it worse "
                         f"(error {cand_mae:.2f} vs {base_mae:.2f} {spec.unit} on the newest ones)")
            return base
        rest = ~train
        hm.model = _continue(cand, Xs[rest], delta[rest], _more_trees(int(rest.sum())))
        hm.model_mae = hm.mae = cand_mae
        hm.skill = 1 - cand_mae / hm.baseline_mae if hm.baseline_mae > 0 else 0.0
        hm.note = (f"{rounds}; error {cand_mae:.2f} {spec.unit} on the newest of them (before: {base_mae:.2f}, "
                   f"no change: {hm.baseline_mae:.2f})")
    else:
        hm.model = _continue(base.model, Xs, delta, _more_trees(len(Xs)))
        hm.mae, hm.model_mae, hm.baseline_mae, hm.skill = base.mae, base.model_mae, base.baseline_mae, base.skill
        hm.test_rows = base.test_rows
        hm.note = f"{rounds}; too few to measure the error again, so the last measured error is shown"
    hm.top_features = _importance(hm.model, list(Xs.columns))
    return hm


def predict_latest(panel: pd.DataFrame, X: pd.DataFrame, spec: Spec,
                   models: dict[int, HorizonModel]) -> pd.DataFrame:
    """Forecast every series from its most recent snapshot."""
    last = panel[T].max()
    if spec.per_series_latest:
        own = panel.groupby(spec.entity)[T].transform("max")
        rows = (panel[T] == own) & (own >= last - pd.Timedelta(minutes=spec.per_series_latest))
    else:
        rows = panel[T] == last
    Xl, pl = X[rows], panel[rows]
    out = pd.DataFrame({"entity": pl[spec.entity].astype(str).values, "now": Xl["now"].values,
                        "at": last}, index=pl.index)
    for h, hm in models.items():
        if hm.model is not None:
            cols = getattr(hm.model, "feature_names_in_", None)  # a saved model may predate a feed change
            Xm = Xl.reindex(columns=list(cols)) if cols is not None else Xl
            out[f"+{h}"] = _bounds(Xl["now"].to_numpy(dtype=float) + hm.model.predict(Xm), Xl, spec)
        else:
            out[f"+{h}"] = Xl["now"].to_numpy(dtype=float)
    return out


def _clean(panel: pd.DataFrame, spec: Spec) -> pd.DataFrame:
    return panel.dropna(subset=[T, spec.entity]).reset_index(drop=True)


def train_all(panel: pd.DataFrame, spec: Spec, use: str = "always",
              min_rows: int = MIN_ROWS) -> tuple[dict[int, HorizonModel], list[str]]:
    """Train every horizon. Returns the models and the series categories they know."""
    panel = _clean(panel, spec)
    cats = sorted(panel[spec.entity].astype(str).unique())
    X = features(panel, spec, cats)
    models = {}
    for h in spec.horizons:
        try:
            models[h] = train_horizon(panel, X, spec, h, use, min_rows)
        except Exception as e:  # a failed horizon must not take the whole forecast down
            log.exception("training %s +%s min failed", spec.feed, h)
            models[h] = HorizonModel(horizon=h, method="persistence", note=f"training failed: {e}")
    return models, cats


def continue_all(panel: pd.DataFrame, spec: Spec, saved: dict[int, HorizonModel], cats: list[str],
                 since: pd.Timestamp, use: str = "always",
                 min_rows: int = MIN_ROWS) -> dict[int, HorizonModel]:
    """Continue every horizon of a saved forecast. Series the saved model never saw are
    treated as unknown, as at prediction time; a full retrain learns them."""
    panel = _clean(panel, spec)
    X = features(panel, spec, cats)
    models = {}
    for h in spec.horizons:
        base = saved.get(h) or HorizonModel(horizon=h, method="persistence")
        try:
            models[h] = continue_horizon(panel, X, spec, h, base, since, use, min_rows)
        except Exception as e:
            log.exception("continuing %s +%s min failed", spec.feed, h)
            base.note = f"kept as it was: continuing failed ({e})"
            models[h] = base
    return models


def untrained(why: str, horizons: tuple[int, ...] = HORIZONS) -> dict[int, HorizonModel]:
    """'No change' for every horizon, with the reason on the model card."""
    return {h: HorizonModel(horizon=h, method="persistence", note=why) for h in horizons}


def predict(panel: pd.DataFrame, spec: Spec, models: dict[int, HorizonModel], cats: list[str]) -> pd.DataFrame:
    """Forecast from the latest snapshot with already trained models (new series: unknown category)."""
    panel = _clean(panel, spec)
    return predict_latest(panel, features(panel, spec, cats), spec, models)
