#!/usr/bin/env bash
# DS2 Insight Agent: everything from a fresh checkout to a running app, in one go.
#
#   1. install   Python virtualenv in .venv + requirements.txt
#   2. collect   (optional) record snapshots of the Cluj feeds for training
#   3. train     fit the XGBoost models on the recorded history -> models/*.joblib
#   4. package   dist/ds2insightagent.tar (container image, docker save format)
#                dist/ds2insight.zip      (Helm chart, data plane tokens filled in from .env)
#   5. serve     the web app on http://127.0.0.1:8080
#
# Usage:
#   ./run.sh                     # all steps
#   ./run.sh --collect 60        # record the feeds for 60 min before training
#   ./run.sh --train-mode continue   # saved models learn the newer history (default without a terminal)
#   ./run.sh --train-mode full       # retrain every model from scratch
#   ./run.sh --no-train          # keep the models already in models/ (same as --train-mode keep)
#   (run from a terminal with saved models and no --train-mode, it asks which one)
#   ./run.sh --no-package        # skip the .tar/.zip
#   ./run.sh --no-install --no-train --no-package   # just start the app
#   ./run.sh --port 9000
#
# Settings (tokens, DATA_SOURCE, CACHE_DIR, ...) come from .env; it is created
# from .env.example if missing. Forecasts need a few hours of recorded history
# to beat "no change"; without enough, training says so and the app still runs.
set -euo pipefail
cd "$(dirname "$0")"

PORT=8080 INSTALL=1 TRAIN=1 PACKAGE=1 SERVE=1 COLLECT_MIN=0 TRAIN_MODE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT="$2"; shift ;;
    --collect) COLLECT_MIN="$2"; shift ;;
    --no-install) INSTALL=0 ;;
    --no-train) TRAIN=0 ;;
    --no-package) PACKAGE=0 ;;
    --no-serve) SERVE=0 ;;
    --train-mode) TRAIN_MODE="$2"; shift ;;
    -h|--help) sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1 (see ./run.sh --help)" >&2; exit 2 ;;
  esac
  shift
done

step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
warn() { printf '\033[33m!! %s\033[0m\n' "$*" >&2; }

AGENT=ds2insight
COMPONENT=ds2insightagent
PY=.venv/bin/python

# ---------------------------------------------------------------- 1. install
if [ "$INSTALL" = 1 ]; then
  step "1/5 install requirements"
  if [ ! -x "$PY" ]; then
    SYS_PY=$(command -v python3 || command -v python) || { echo "need Python 3.11+" >&2; exit 1; }
    "$SYS_PY" -m venv .venv
  fi
  "$PY" -m pip install --quiet --upgrade pip
  "$PY" -m pip install --quiet -r requirements.txt
  echo "installed into .venv"
fi
[ -x "$PY" ] || { echo ".venv is missing: run without --no-install first" >&2; exit 1; }

if [ ! -f .env ]; then
  cp .env.example .env
  warn ".env created from .env.example: put the three feed tokens in it and set DATA_SOURCE=endpoints"
fi

# ---------------------------------------------------------------- 2. collect
if [ "$COLLECT_MIN" != 0 ]; then
  step "2/5 record the feeds for $COLLECT_MIN min"
  timeout --signal=INT "$((COLLECT_MIN * 60))" "$PY" scripts/collect.py || true
else
  step "2/5 record the feeds"
  # One snapshot so the history datasets exist; the running app keeps recording.
  "$PY" scripts/collect.py --once || warn "could not record the feeds (tokens in .env?)"
fi

# ---------------------------------------------------------------- 3. train
if [ "$TRAIN" = 1 ] && [ -z "$TRAIN_MODE" ]; then
  if [ -t 0 ] && ls models/forecast_*.joblib >/dev/null 2>&1; then
    "$PY" scripts/train.py --mode keep | tail -n +5
    printf '\nSaved models found. [c]ontinue training them on the newer history (fast), [f]ull retrain from\n'
    printf 'scratch (slow), or [k]eep them as they are? [C/f/k] '
    read -r answer || answer=""
    case "${answer,,}" in f|full) TRAIN_MODE=full ;; k|keep) TRAIN_MODE=keep ;; *) TRAIN_MODE=continue ;; esac
  else
    TRAIN_MODE=continue
  fi
fi
case "$TRAIN_MODE" in ""|continue|full|keep) ;; *) echo "--train-mode must be continue, full or keep" >&2; exit 2 ;; esac
[ "$TRAIN_MODE" = keep ] && TRAIN=0
if [ "$TRAIN" = 1 ]; then
  step "3/5 train the models ($TRAIN_MODE)"
  "$PY" scripts/train.py --mode "$TRAIN_MODE" || warn "some models were not trained (see above); the app uses 'no change' forecasts for them"
else
  step "3/5 train the models: skipped"
fi

# ---------------------------------------------------------------- 4. package
if [ "$PACKAGE" = 1 ]; then
  step "4/5 package dist/$COMPONENT.tar and dist/$AGENT.zip"
  mkdir -p dist
  TAG=$(sed -n 's/^appVersion: *"\{0,1\}\([^"]*\)"\{0,1\}$/\1/p' chart/$AGENT/Chart.yaml)
  ENGINE=$(command -v docker || command -v podman || true)
  ls models/*.joblib >/dev/null 2>&1 || warn "no trained models in models/; the image will start with 'no change' forecasts"
  if [ -n "$ENGINE" ]; then
    # Fully qualified so podman doesn't save it as localhost/<name>; docker loads it as $COMPONENT:$TAG.
    IMAGE=docker.io/library/$COMPONENT:$TAG
    "$ENGINE" build --platform linux/amd64 -t "$IMAGE" .
    rm -f dist/$COMPONENT.tar
    if [[ "$ENGINE" == *podman ]]; then
      "$ENGINE" save --format docker-archive -o dist/$COMPONENT.tar "$IMAGE"
    else
      "$ENGINE" save -o dist/$COMPONENT.tar "$IMAGE"
    fi
    echo "image: dist/$COMPONENT.tar ($IMAGE)"
  else
    warn "no docker or podman: dist/$COMPONENT.tar not built"
  fi

  # The chart in git keeps the tokens empty; the zip gets them from .env.
  BUILD=$(mktemp -d)
  trap 'rm -rf "$BUILD"' EXIT
  cp -r chart/$AGENT "$BUILD/$AGENT"
  "$PY" - "$BUILD/$AGENT/values.yaml" "dist/$AGENT.zip" "$BUILD" "$AGENT" \
      VEHICLES_TOKEN BIKES_TOKEN PARKING_TOKEN AIR_TOKEN DATAPLANE_URL SI_DATAPLANE_URL \
      SI_TRAFFIC_TOKEN SI_AIR_TOKEN SI_BIKES_TOKEN SI_STREETS_TOKEN SI_DISTRICTS_TOKEN SI_SETTLEMENTS_TOKEN SI_GEO_TOKEN <<'EOF'
import os, re, sys, zipfile
from pathlib import Path
values, zip_path, build, agent, keys = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5:]
env = {}
for line in Path(".env").read_text().splitlines():
    if "=" in line and not line.lstrip().startswith("#"):
        k, v = line.split("=", 1)
        env[k.strip()] = v.split(" #")[0].strip().strip('"').strip("'")
text = values.read_text()
for k in keys:
    v = env.get(k) or os.environ.get(k, "").strip()
    if not v:
        print(f"  {k}: not in .env, left as is")
        continue
    if '"' in v or "\\" in v:
        sys.exit(f"{k} contains a quote or backslash")
    text, n = re.subn(rf'^(\s*{k}: )".*"$', lambda m: f'{m.group(1)}"{v}"', text, flags=re.M)
    print(f"  {k}: {'set' if n else 'NOT FOUND in values.yaml'}")
values.write_text(text)
zip_path.unlink(missing_ok=True)
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted((build / agent).rglob("*")):
        z.write(f, f.relative_to(build))
print(f"chart: {zip_path}")
EOF
  echo "Upload both to the DS2 Module Marketplace. URL once deployed: https://$COMPONENT.hackathon.ds2.icelab.cloud"
else
  step "4/5 package: skipped"
fi

# ---------------------------------------------------------------- 5. serve
if [ "$SERVE" = 1 ]; then
  step "5/5 serve on http://127.0.0.1:$PORT (Ctrl+C stops)"
  exec "$PY" -m uvicorn app.main:app --host 0.0.0.0 --port "$PORT"
fi
