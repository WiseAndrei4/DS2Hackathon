"""Record snapshots of the three Cluj feeds for training, without the web server.

    python scripts/collect.py                 # every POLL_INTERVAL_S (default 300 s) until Ctrl+C
    python scripts/collect.py --interval 120  # every 2 min
    python scripts/collect.py --once          # one snapshot of each feed

Appends to <CACHE_DIR>/history/<feed>.jsonl, the same files the server's
recorder writes, so both can feed scripts/train.py. Tokens come from .env.
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings  # noqa: E402
from app.sources.endpoint_source import EndpointSource  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--interval", type=float, help="seconds between rounds (default POLL_INTERVAL_S)")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--cache-dir", help="CACHE_DIR to write history/ into")
    args = ap.parse_args()

    s = Settings(data_source="endpoints")
    if args.cache_dir:
        s = s.model_copy(update={"cache_dir": Path(args.cache_dir)})
    src = EndpointSource(s)
    src.feeds = {k: f for k, f in src.feeds.items() if f.history}  # only the live Cluj feeds are recorded
    if not src.feeds:
        print("no feed tokens: set VEHICLES_TOKEN, BIKES_TOKEN, PARKING_TOKEN in .env", file=sys.stderr)
        return 1
    interval = args.interval or s.poll_interval_s or 300
    print(f"recording {', '.join(src.feeds)} to {src.dir}" + ("" if args.once else f" every {interval:g} s (Ctrl+C stops)"))
    try:
        while True:
            t0 = time.time()
            for key in src.feeds:
                try:
                    src.snapshot(key)
                    status = f"{len(src.history(key))} snapshots"
                except Exception as e:  # keep going; the next round may work
                    status = f"failed: {e}"
                print(f"{datetime.now():%H:%M:%S} {key:<9} {status}")
            if args.once:
                return 0
            time.sleep(max(0.0, interval - (time.time() - t0)))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
