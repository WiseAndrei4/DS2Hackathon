"""Fit the ML models on the recorded history and save them to MODEL_DIR.

    python scripts/train.py                     # continue the saved models on the newer history
    python scripts/train.py --mode full         # retrain every model from scratch
    python scripts/train.py --mode keep         # leave the saved models as they are (just list them)
    python scripts/train.py --feeds parking     # one feed
    python scripts/train.py --no-sites          # forecasts only
    python scripts/train.py --cache-dir /path   # history recorded elsewhere (<cache-dir>/history/*.jsonl)

Cluj-Napoca: reads the snapshots the agent (or scripts/collect.py) recorded,
one JSON line per snapshot in <CACHE_DIR>/history/<feed>.jsonl. Works offline:
the data plane is not contacted when history exists.
Murska Sobota: the provider keeps the hourly history itself, so training reads
up to SI_TRAIN_PAGES pages of it (1000 rows each) from the data plane, one page
at a time. A running server picks up the new models on its next request; no
restart needed.

Modes:
- continue (default): each saved forecast model keeps its trees and adds new
  ones learned from the history newer than its last training; it is kept as
  it was if there is too little new history, or if continuing made it worse
  (ML_USE_MODEL=when_better). A feed without a saved model is trained in full.
- full: every model from scratch on all the history (after code changes, or
  to learn stations / counters the saved model never saw).
- keep: nothing is fitted; the saved models are listed with their age.
The bike-station site model is small and is always refitted in full (not in keep).
Murska Sobota's provider history is cached in <CACHE_DIR>/history/*.provider.json,
so only the hours since the last run are downloaded, in either mode.

Models:
- forecast_<feed>.joblib: XGBoost, one regressor per horizon (15/30/60 min),
  predicting the change of bikes per station / free spaces per car park /
  public transport speed per ~1 km area. Scored on the most recent 20% of the
  history against "no change"; kept only where it beats it.
- forecast_si_traffic.joblib / forecast_si_air.joblib: the same, 1/3/6 h
  ahead, for vehicles per hour per traffic counter and PM10 per air station.
- si_traffic_air_link.joblib: how PM10 follows traffic where both overlap
  (a correlation, not a fitted model).
- bike_sites.joblib: XGBoost regressor of station use (bikes taken + returned
  per hour) from a place's surroundings, used to rank new station sites.
  Cross-validated on the existing stations.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings  # noqa: E402
from app.ml.engine import CLUJ_FEEDS, FEEDS, MobilityML  # noqa: E402
from app.ml.forecast import hlabel  # noqa: E402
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
    for feed in CLUJ_FEEDS:
        if not getattr(s, f"{feed}_token") and (hist / f"{feed}.jsonl").exists():
            s = s.model_copy(update={f"{feed}_token": "offline"})
    src = EndpointSource(s)
    return MobilityML(s, src, Pipeline(s, src))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feeds", default=",".join(FEEDS), help="comma-separated: " + ",".join(FEEDS))
    ap.add_argument("--mode", choices=("continue", "full", "keep"), default="continue",
                    help="continue the saved models (default), retrain them in full, or keep them as they are")
    ap.add_argument("--no-sites", action="store_true", help="skip the bike-station site model")
    ap.add_argument("--cache-dir", help="CACHE_DIR holding history/*.jsonl (default from .env / settings)")
    ap.add_argument("--model-dir", help="where to save the models (default MODEL_DIR)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    ml = build(args)
    print(f"history: {ml.source.dir}\nmodels:  {ml.store.dir}\nmode:    {args.mode}\n")
    feeds = [f.strip() for f in args.feeds.split(",") if f.strip()]
    if args.mode == "keep":
        for feed in feeds:
            saved = ml.store.load(f"forecast_{feed}.joblib")
            if saved:
                print(f"== {feed}: kept, trained {saved['saved_at'][:16].replace('T', ' ')} UTC on history up to "
                      f"{str(saved.get('history_to', '?'))[:16].replace('T', ' ')} "
                      f"({saved.get('rounds', 1)} training round{'s' if saved.get('rounds', 1) > 1 else ''})")
            else:
                print(f"== {feed}: no saved model (forecasts assume no change until it is trained)")
        return 0
    failed = 0
    for feed in feeds:
        if ml.is_si(feed):
            if not ml.available(feed):
                print(f"== {feed}: no token in .env, skipped\n")
                continue
            print(f"== {feed} (provider history, up to {ml.s.si_train_pages} pages; only new hours are downloaded)")
            snaps = 1
        else:
            snaps = len(ml.source.history(feed)) if ml.available(feed) else 0
            print(f"== {feed} ({snaps} snapshots)")
        if not snaps:
            print("   no history recorded; run scripts/collect.py (or the server) first\n")
            failed += 1
            continue
        t0 = time.time()
        try:
            models = ml.train_forecast(feed, mode=args.mode)
        except Exception as e:
            print(f"   failed: {e}\n")
            failed += 1
            continue
        deep = getattr(ml.source, "last_deep", None)
        if ml.is_si(feed) and deep and deep.get("key") == feed:
            print(f"   history: {deep['cached']:,} rows cached, {deep['new']:,} new downloaded, {deep['rows']:,} used")
        for h, m in models.items():
            line = f"   +{hlabel(h):>6}  {m.method:<11}"
            if m.baseline_mae is not None:
                line += (f" MAE {m.model_mae:.2f} vs no-change {m.baseline_mae:.2f} "
                         f"(skill {100 * (m.skill or 0):+.0f}%, train {m.train_rows}, test {m.test_rows})")
            print(line)
            if m.note and (args.mode == "continue" or not m.top_features):
                print(f"            {m.note}")
            if m.top_features:
                print(f"            top features: {', '.join(m.top_features)}")
        print(f"   saved {ml.store.path(f'forecast_{feed}.joblib')} in {time.time() - t0:.0f}s\n")

    if ml.available("si_traffic") and ml.available("si_air"):
        print("== Murska Sobota: how PM10 follows traffic")
        try:
            info = ml.train_si_link()
            if info and info.get("r") is not None:
                print(f"   {info['hours']} shared hours, correlation {info['r']:+.2f}; PM10 {info['pm10_busy']:.0f} µg/m³ "
                      f"in the busiest quarter of hours, {info['pm10_quiet']:.0f} in the quietest")
            else:
                print(f"   the two histories overlap for {info.get('hours', 0) if info else 0} hours only; "
                      "raise SI_TRAIN_PAGES to read further back")
            print(f"   saved {ml.store.path('si_traffic_air_link.joblib')}\n")
        except Exception as e:
            print(f"   failed: {e}\n")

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
