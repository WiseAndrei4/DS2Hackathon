"""Fit the ML models on the recorded history and save them to MODEL_DIR.

    python scripts/train.py                     # every feed + the bike-station site model
    python scripts/train.py --feeds parking     # one feed
    python scripts/train.py --no-sites          # forecasts only
    python scripts/train.py --cache-dir /path   # history recorded elsewhere (<cache-dir>/history/*.jsonl)

Reads the snapshots the agent (or scripts/collect.py) recorded, one JSON line
per snapshot in <CACHE_DIR>/history/<feed>.jsonl. Works offline: the data
plane is not contacted when history exists. A running server picks up the new
models on its next request; no restart needed.

Models:
- forecast_<feed>.joblib: XGBoost, one regressor per horizon (15/30/60 min),
  predicting the change of bikes per station / free spaces per car park /
  public transport speed per ~1 km area. Scored on the most recent 20% of the
  history against "no change"; kept only where it beats it.
- bike_sites.joblib: XGBoost regressor of station use (bikes taken + returned
  per hour) from a place's surroundings, used to rank new station sites.
  Cross-validated on the existing stations.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings  # noqa: E402
from app.ml.engine import FEEDS, MobilityML  # noqa: E402
from app.pipeline import Pipeline  # noqa: E402
from app.sources.endpoint_source import EndpointSource  # noqa: E402


def build(args) -> MobilityML:
    s = Settings(data_source="endpoints", poll_interval_s=0, ml_auto_train=False)
    upd = {}
    if args.cache_dir:
        upd["cache_dir"] = Path(args.cache_dir)
    if args.model_dir:
        upd["model_dir"] = Path(args.model_dir)
    s = s.model_copy(update=upd)
    hist = s.cache_dir / "history"
    # Training only reads the history files, so a feed without a token in .env is
    # still trained if its history exists (the placeholder token is never sent).
    for feed in FEEDS:
        if not getattr(s, f"{feed}_token") and (hist / f"{feed}.jsonl").exists():
            s = s.model_copy(update={f"{feed}_token": "offline"})
    src = EndpointSource(s)
    return MobilityML(s, src, Pipeline(s, src))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feeds", default=",".join(FEEDS), help="comma-separated: " + ",".join(FEEDS))
    ap.add_argument("--no-sites", action="store_true", help="skip the bike-station site model")
    ap.add_argument("--cache-dir", help="CACHE_DIR holding history/*.jsonl (default from .env / settings)")
    ap.add_argument("--model-dir", help="where to save the models (default MODEL_DIR)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    ml = build(args)
    print(f"history: {ml.source.dir}\nmodels:  {ml.store.dir}\n")
    failed = 0
    for feed in [f.strip() for f in args.feeds.split(",") if f.strip()]:
        snaps = len(ml.source.history(feed)) if ml.available(feed) else 0
        print(f"== {feed} ({snaps} snapshots)")
        if not snaps:
            print("   no history recorded; run scripts/collect.py (or the server) first\n")
            failed += 1
            continue
        try:
            models = ml.train_forecast(feed)
        except Exception as e:
            print(f"   failed: {e}\n")
            failed += 1
            continue
        for h, m in models.items():
            line = f"   +{h:>2} min  {m.method:<11}"
            if m.baseline_mae is not None:
                line += (f" MAE {m.model_mae:.2f} vs no-change {m.baseline_mae:.2f} "
                         f"(skill {100 * (m.skill or 0):+.0f}%, train {m.train_rows}, test {m.test_rows})")
            print(line)
            if m.top_features:
                print(f"            top features: {', '.join(m.top_features)}")
            elif m.note:
                print(f"            {m.note}")
        print(f"   saved {ml.store.path(f'forecast_{feed}.joblib')}\n")

    if not args.no_sites and ml.available("bikes"):
        print("== bike station site model")
        try:
            card = ml.train_site()
            print(f"   {card.method}: {card.note}")
            if card.cv_r2 is not None:
                print(f"   cross-validated R2 {card.cv_r2:+.2f}, rank correlation {card.cv_rank_corr:+.2f}")
            if card.top_features:
                print(f"   top features: {', '.join(card.top_features)}")
            print(f"   saved {ml.store.path('bike_sites.joblib')}")
        except Exception as e:
            print(f"   failed: {e}")
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
