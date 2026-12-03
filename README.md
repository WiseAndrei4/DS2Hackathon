# DS2 Insight Agent

**City data from two DS2 pilots, cleaned, forecast and explained.**

An agent for the DS2 hackathon. It reads two pilots through the DS2 data space and switches between them in the app:

- **Cluj-Napoca, Romania**: live public transport, bike-sharing and car-park feeds, and daily air quality. It forecasts the next hour with models trained on the snapshots it records, and suggests where to add bike stations, bus or bike lanes, new stops and mobility hubs.
- **Murska Sobota, Slovenia**: hourly traffic counts, air quality stations, bike hire docks, and the street, settlement and district registers. It forecasts traffic and PM10 1–6 hours ahead from the provider's own history, and suggests bike stations for unserved settlements, rush-hour measures and clean-air measures.

Every dataset is checked and cleaned first, and everything is explained in plain words, with charts (and maps where the data has coordinates). It all runs inside one container, with no external AI service.

![Home screen](docs/home.png)

This README is a tutorial: it covers running the agent locally, training it on recorded data, and packaging it for the DS2 Marketplace. The motivation and results are in [WRITEUP.md](WRITEUP.md).

---

## Contents

1. [Requirements](#1-requirements)
2. [Code and tokens](#2-code-and-tokens)
3. [Run everything with one command](#3-run-everything-with-one-command)
4. [Tour the app](#4-tour-the-app)
5. [Record more history and retrain](#5-record-more-history-and-retrain)
6. [Ship it to the DS2 Marketplace](#6-ship-it-to-the-ds2-marketplace)
7. [Use other data](#7-use-other-data)
8. [How it works](#8-how-it-works)
9. [Reference](#9-reference): settings, API, project layout
10. [Troubleshooting](#10-troubleshooting)

---

## 1. Requirements

- **Python 3.11 or newer** (`python3 --version`)
- **docker or podman**, only to build the Marketplace image (step 4 of `run.sh`; it is skipped with a warning otherwise)
- **The data plane tokens**: four for Cluj-Napoca (vehicles, bikes, parking, air quality) and seven for Murska Sobota, listed in the DS2 catalog under each dataset's *API Access Details*. Either pilot works on its own; a missing token just hides that dataset.
- An internet connection: the feeds are live, and the maps load OpenStreetMap tiles.

## 2. Code and tokens

```bash
git clone <this repository> ds2insight && cd ds2insight
cp .env.example .env
```

Open `.env` and fill in:

```ini
DATA_SOURCE=endpoints
DATAPLANE_URL=https://ds2dataplane.idt.transilvaniait.ro/api/public
VEHICLES_TOKEN=...
BIKES_TOKEN=...
PARKING_TOKEN=...
AIR_TOKEN=...               # daily PM10 for the city (the 4th Cluj token)
CACHE_DIR=data/cache        # where recorded history is kept (survives reboots)

# Murska Sobota, Slovenia (optional; its own data plane, same token scheme)
SI_DATAPLANE_URL=https://ds2dataplane.ds2b.murska-sobota.si/api/public
SI_TRAFFIC_TOKEN=...
SI_AIR_TOKEN=...
SI_BIKES_TOKEN=...
SI_STREETS_TOKEN=...
SI_DISTRICTS_TOKEN=...
SI_SETTLEMENTS_TOKEN=...
SI_GEO_TOKEN=...
```

Any token left out just hides that dataset.

`.env` is ignored by git, so the tokens never get committed.

## 3. Run everything with one command

```bash
./run.sh
```

It runs five steps and prints a header for each:

| Step | What happens | Output |
|---|---|---|
| **1. install** | Creates `.venv` and installs `requirements.txt` | `installed into .venv` |
| **2. collect** | Records one snapshot of each live Cluj feed into `data/cache/history/` | one line per feed with its snapshot count |
| **3. train** | Continues (or retrains, or keeps) the forecast models and fits the bike-station site model; saves them in `models/`. Murska Sobota's history is downloaded from the provider and cached | each horizon's error next to "no change" |
| **4. package** | Builds `dist/ds2insightagent.tar` (container image) and `dist/ds2insight.zip` (Helm chart with the tokens) | `image: …` and `chart: …` |
| **5. serve** | Starts the web app | `serve on http://127.0.0.1:8080` |

Open **http://127.0.0.1:8080**. Stop the app with `Ctrl+C`.

Useful variations:

```bash
./run.sh --no-install --no-train --no-package   # just start the app
./run.sh --collect 60                           # record the feeds for 60 min, then train
./run.sh --train-mode full                      # retrain from scratch (continue | full | keep; asks if not given)
./run.sh --no-package                           # skip the slow image build
./run.sh --no-serve                             # build and package, don't start the app
./run.sh --port 9000
./run.sh --help
```

> **First run with no history?** That's fine. Training reports what it can't fit yet and the app uses "no change" forecasts until there is enough data. While it runs, the app records a snapshot of every live Cluj feed every 5 minutes, so history builds up on its own. Murska Sobota needs no recording: its provider keeps a long hourly history, so its forecasts can be trained on the first run.

## 4. Tour the app

**Pick a dataset.** Click a card on the home screen, or use the *Dataset* menu and press *Analyze*. Each feed comes in two forms:

| Dataset | What it is |
|---|---|
| Public transport vehicles (live) | GPS of every bus, trolleybus and tram right now (~420) |
| Public transport traffic by area (history) | vehicles and speed per ~1 km area, over the recorded snapshots |
| Bike-sharing stations (live / history) | bikes and free docks at each of ~40 stations |
| Car parks (live / history) | free spaces, occupancy and cars in/out at each car park |
| Air quality (Cluj-Napoca) | daily PM10 for the city as a whole: index band, EU limit and WHO guideline days, trend, weekday pattern |

**Switch city.** When the Slovenian tokens are set, a *City* menu appears in the header and swaps between
Cluj-Napoca and Murska Sobota (the choice is remembered). Murska Sobota's datasets:

| Dataset | What it is |
|---|---|
| Traffic counts | vehicles per hour at each traffic counter (the newest `SI_MAX_PAGES` × `SI_PAGE_SIZE` rows of the provider's history): the newest hours against the usual for that weekday and hour, rush hours, weekday vs weekend, week-on-week trend; forecast 1/3/6 h ahead |
| Air quality | PM1, PM10, PM2.5, O₃ and NO₂ per station on the European Air Quality Index with health advice, EU limit and WHO guideline days, daily pattern, dirtiest stations; PM10 forecast 1/3/6 h ahead. Readings above 1000 µg/m³ are dropped as sensor faults |
| Bike hire docking stations | stations and docks by municipality, and which settlements of Murska Sobota have one |
| Streets, Settlements, City districts | the registers joined with the bike stations: which settlements the bike network reaches, street types, villages with house numbers only |
| Geo entities | listed, but the provider publishes no data for it yet (so there are no maps for Murska Sobota) |

The provider keeps these as hourly histories or reference lists, so nothing is recorded: the forecasts train on
the provider's own history (`scripts/train.py` reads `SI_TRAIN_PAGES` pages). *What the city could build or change*
suggests bike docking stations for the settlements without one, rush-hour measures at the counters with the
sharpest peaks and clean-air measures at the stations that break the EU PM10 limit most often, and measures how
PM10 follows traffic where the two histories overlap.

**Choose who it's for.** *Explain for* changes which findings the summary puts first:
- *Anyone*: the general picture
- *Commuter*: where to go and what to expect
- *City officer*: forecasts, maintenance, accessibility, trends
- *Data engineer*: data quality, anomalies, correlations

**Read the page, top to bottom:**

- **What this data says**: a short summary of the key findings.
- **Data quality**: a 0–100 score and every problem found (missing values, duplicates, impossible values, stale data).
- **Explain this data**: two views, each split into sections with their own charts. *Analyze the data* opens by itself.

  | View | Sections |
  |---|---|
  | What is this data? | **In brief**: what it records, where it comes from, the time span, a map · **Every field** in plain words, with missing values and distributions · **How reliable it is**: how the score is computed, every problem, what was cleaned |
  | Analyze the data | **Right now** (car parks, bikes and docks, busiest and slowest areas; Murska Sobota: each counter against its usual hour, each air station on the index, bike access per settlement; Cluj air: the latest days) · **The next hour(s)**: the forecast, biggest rises and drops, how far to trust it · **What the city could build or change**: new bike stations, lanes, stops, mobility hubs (Murska Sobota: stations for unserved settlements, rush-hour and clean-air measures) · **Everything else that stands out** · **Unusual records** · **How the forecasts work**: each model's error against "no change", and what it looks at most |

  Sections a dataset cannot support (no forecast for a register, no unusual records found) are left out. The single
  sections stay available through the API (`POST /api/datasets/{id}/explain` with `topic` = `overview`, `now`, `forecast`, ...).

- **Findings**, **What the agent cleaned before analysing** (a numbered list of every cleaning step, with a download of the cleaned data as CSV; click its heading to hide or show it, the choice is remembered), **Fields in this dataset** and **Unusual records** sit below.

Click **DS2 Insight Agent** in the top-left corner to go back to the home screen.

![A forecast explanation](docs/forecast.png)

## 5. Record more history and retrain

The Cluj forecasts learn from snapshots the agent records (one every `POLL_INTERVAL_S`, default 5 min). More history means better models: a few hours to beat "no change", a few days to learn the daily rhythm. The Murska Sobota forecasts learn from the provider's own hourly history (`SI_TRAIN_PAGES` pages, about a year of traffic and four months of air quality), so they need no recording.

```bash
./run.sh --no-install --no-package --collect 120   # record for 2 hours, train, serve
# or, step by step:
.venv/bin/python scripts/collect.py                 # record until Ctrl+C
.venv/bin/python scripts/train.py                   # continue the saved models on the newer history
```

A running app picks up newly trained models on its next request; no restart needed.

**Continue, retrain or keep.** Trained models are saved in `models/` and reused. Each training run picks one of three modes:

| Mode | What happens | When |
|---|---|---|
| `continue` (default) | Each saved model keeps its trees and adds new ones learned only from the history newer than its last training. It stays as it was if there is too little new history, or (with `ML_USE_MODEL=when_better`) if continuing made it worse on the newest data. A feed with no saved model is trained in full. | After recording more history; fast |
| `full` | Every model from scratch on all the history | After changing the code or settings, or when new stations / counters appeared (a continued model treats them as unknown) |
| `keep` | Nothing is fitted; the saved models are listed with their age | To start the app quickly |

```bash
.venv/bin/python scripts/train.py --mode full
./run.sh --train-mode keep          # also: continue, full; --no-train = keep
```

Run from a terminal with saved models and no `--train-mode`, `./run.sh` lists them and asks. The API does the same
with `POST /api/ml/train?mode=continue|full|keep`. `GET /api/ml/status` shows each model's training rounds and how
far its history reaches. Murska Sobota's history is cached in `data/cache/history/*.provider.json`, so either mode
downloads only the hours published since the last run (the first run reads `SI_TRAIN_PAGES` pages).

**How the models are judged.** Each forecast horizon is trained on the older 80% of the history and scored on the newest 20%, against simply assuming nothing changes. The score is always shown in the app ("How the forecasts work", and in the findings).

**Working with a short history.** With only an hour or two of data, two settings matter:

| Setting | Default | Meaning |
|---|---|---|
| `ML_USE_MODEL` | `always` | Use the trained model even if, on this short history, it isn't yet better than "no change". `when_better` uses it only when it beats "no change". |
| `ML_MIN_ROWS` | `30` | Fewest examples needed to fit a horizon. A horizon with fewer falls back to "no change" and says why. |

Back up `data/cache/history/`: it is the training data.

## 6. Ship it to the DS2 Marketplace

```bash
./run.sh --no-serve
```

This writes the two files the Marketplace expects:

- `dist/ds2insightagent.tar`: the container image (`docker save` format, linux/amd64). It includes the models in `models/`, so train first.
- `dist/ds2insight.zip`: the Helm chart from `chart/ds2insight/`, with the data plane tokens filled in from `.env`. The chart in git keeps them empty.

Upload both, then ask the organisers to deploy. The agent is then reachable at `https://ds2insightagent.hackathon.ds2.icelab.cloud`.

Before uploading:
- Compare `chart/ds2insight/templates/ds2insightagent.yaml` with the organisers' `chart/hackathonmodule` template. It uses `ds2modulebase4`; if theirs uses another base chart, change only `spec.chart`.
- To release a new version, bump `appVersion` in `Chart.yaml` and `image.tag` in the template together.

In the deployed container, `POST /api/ml/train` retrains on the history the container recorded itself. `ML_AUTO_TRAIN=true` makes it retrain every 30 minutes.

## 7. Use other data

**Through a DS2 connector** (contract agreements instead of direct data plane access):

1. Set `DATA_SOURCE=connector` and `CONNECTOR_MANAGEMENT_URL` (in-cluster: `http://ds2controlplane.<ns>:8081/api/management`).
2. Set `CONNECTOR_API_KEY` if the management API needs a token.
3. Open `GET /api/connector/agreements` to see the raw agreements; each one is listed as a dataset.
4. If transfers fail because the provider address is unknown, set `PROVIDER_DSP_URL`.

The agent recognises the pilot feeds by their columns, so the same cleaning, forecasts and explanations apply whichever way the data arrives. The EDC Management API v3 paths are all in `app/connector/edc_client.py`.

**Local files.** `DATA_SOURCE=local` reads the files in `samples/` (CSV, JSON, GeoJSON, Excel, Parquet, XML). The files there are **synthetic**, made by `scripts/make_samples.py` to mimic messy real exports; they are not DS2 pilot data. Live-feed explanations (right now, forecast, planning) need the pilot feeds.

## 8. How it works

```
DS2 data plane / EDC connector          this container
──────────────────────────────          ───────────────────────────────────────────────────────────
Cluj-Napoca: vehicles, bikes,   ──► bytes ──► ingest      bytes → table (CSV/JSON/GeoJSON/XLSX/Parquet/XML)
  parking, air quality                       normalize   types, units, decimal commas, "N/A"/-999, dates
Murska Sobota: traffic, air,                 domain      recognise the feed, plain-English names, derived fields
  bike docks, registers                      quality     checks → 0–100 score
                                             insights    unusual records, trends, daily patterns, links between values
                                             ml          forecasts and planning suggestions
                                             explain     summary per audience, two explanation views, charts
Cluj recorder (every 5 min) ──► data/cache/history/*.jsonl ─────────┐
Murska Sobota provider history ──► data/cache/history/*.provider.json ┴──► scripts/train.py ──► models/*.joblib
```

| Model | Predicts | From |
|---|---|---|
| Forecast (gradient-boosted trees, one per horizon per feed) | Cluj: bikes at each station, free spaces at each car park, bus speed in each ~1 km area, 15/30/60 min ahead | recent changes, time of day and week, the place itself, cars in/out |
| Forecast (same method, hourly) | Murska Sobota: vehicles per hour at each traffic counter, PM10 at each air station, 1/3/6 h ahead | the value now, changes over 1 h, 3 h and since the same hour yesterday, time of day and week, which counter or station |
| Bike access (rule) | Murska Sobota settlements without a docking station, largest first | bike docks matched to the settlement and street registers |
| Rush hours, clean air (rule) | counters with the sharpest weekday peak; stations that break the EU PM10 limit most often; how PM10 follows traffic | traffic and air history |
| Bike-station site model (gradient-boosted trees) | how much a new station would be used | public transport nearby, car-park pressure, nearby stations, distance to centre |
| Lane corridors (rule) | areas where many vehicles on many lines are persistently slow | traffic history |
| Transit gaps (rule) | busy places with little public transport nearby | demand vs. supply |
| Mobility hubs, rebalancing | car parks that are often full; stations about to run empty/full | parking history, bike forecast |
| Unusual records (isolation forest) | records far from all the others | any numeric data |

The four hackathon themes map onto this code:

| Theme | Where |
|---|---|
| Data retrieval | `app/connector/`, `app/sources/` |
| Data normalization | `app/analysis/normalize.py`, `app/analysis/domain.py`; cleaned data at `/api/datasets/{id}/normalized.csv` |
| Data quality checks | `app/analysis/quality.py` |
| Data addition (meaning) | `app/ml/`, `app/analysis/insights.py`, `app/explain/` |

## 9. Reference

### Settings (`.env`)

| Variable | Default | |
|---|---|---|
| `DATA_SOURCE` | `endpoints` | `endpoints` (the pilots' data planes), `connector` (EDC), `local` (files in `samples/`) |
| `DATAPLANE_URL`, `VEHICLES_TOKEN`, `BIKES_TOKEN`, `PARKING_TOKEN` | | data plane access for `endpoints` |
| `SI_DATAPLANE_URL`, `SI_TRAFFIC_TOKEN`, `SI_AIR_TOKEN`, `SI_BIKES_TOKEN`, `SI_STREETS_TOKEN`, `SI_DISTRICTS_TOKEN`, `SI_SETTLEMENTS_TOKEN`, `SI_GEO_TOKEN` | | Murska Sobota (Slovenia) pilot, optional |
| `SI_PAGE_SIZE`, `SI_MAX_PAGES` | `1000`, `5` | how much of the Slovenian traffic and air history the app reads (newest first) |
| `SI_TRAIN_PAGES` | `30` | how much of it training reads (traffic ~14 days a page, air ~3 days a page) |
| `AIR_TOKEN` | | Cluj-Napoca daily air quality |
| `POLL_INTERVAL_S` | `300` | seconds between recorded snapshots; `0` = don't record |
| `CACHE_DIR` | `/tmp/ds2insight-cache` | recorded history; set `data/cache` to keep it |
| `MODEL_DIR` | `models` | where trained models are saved and loaded |
| `ML_USE_MODEL` | `always` | `always` or `when_better` (see step 5) |
| `ML_MIN_ROWS` | `30` | fewest examples to fit a forecast horizon |
| `ML_AUTO_TRAIN` | `false` | `true` = the server retrains by itself every 30 min |
| `CONNECTOR_MANAGEMENT_URL`, `CONNECTOR_API_KEY`, `PROVIDER_DSP_URL`, `PROVIDER_ID` | | connector mode |

### API

| Method | Path | |
|---|---|---|
| GET | `/` | Web app |
| GET | `/health` | Status, data source, feeds with forecasts |
| GET | `/api/datasets` | Datasets |
| POST | `/api/datasets/{id}/analyze` | `{"persona": "general\|commuter\|city_officer\|data_engineer"}` → full report |
| GET | `/api/datasets/{id}/topics` | The two explanation views: `about`, `analysis` |
| POST | `/api/datasets/{id}/explain` | `{"topic": "about\|analysis"}` → text + `sections` (title, text, charts each); single parts too: `overview\|fields\|quality\|findings\|anomalies\|now\|forecast\|planning\|models` |
| POST | `/api/datasets/{id}/ask` | `{"question": "..."}` → answer from a local intent classifier (not used by the UI) |
| GET | `/api/forecast/{vehicles\|bikes\|parking\|si_traffic\|si_air}` | Forecasts (15/30/60 min for Cluj, 1/3/6 h for Murska Sobota) + model cards |
| GET | `/api/plan?region=cluj\|murska_sobota` | What the city could build or change |
| GET | `/api/ml/status` | History, training rounds and model status per feed |
| POST | `/api/ml/train?mode=continue\|full\|keep&feeds=...&sites=true` | Continue, retrain or keep the models |
| GET | `/api/datasets/{id}/normalized.csv` | Cleaned data |
| POST | `/api/datasets/{id}/refresh` | Drop caches / re-run the transfer |
| GET | `/api/connector/agreements` | Raw agreements (connector mode) |

Interactive API docs: http://127.0.0.1:8080/docs

### Project layout

```
run.sh                  one command: install, collect, train, package, serve
app/main.py             HTTP API and web app
app/static/index.html   the web app (charts and maps drawn in the browser)
app/sources/            where data comes from: data plane endpoints (both pilots), EDC connector, local files
app/analysis/           cleaning, feed recognition, quality checks, findings; air.py: air quality index and limits
app/ml/                 forecasts, planning, model storage; murska.py: Murska Sobota now-views and plan
app/explain/            summaries, explanation views, chart specs; regional.py: Murska Sobota and Cluj air
scripts/collect.py      record snapshots without the web app
scripts/train.py        continue / retrain / keep the models (--mode)
chart/ds2insight/       Helm chart for the Marketplace
models/                 trained models (baked into the image)
data/cache/history/     recorded Cluj snapshots and cached Murska Sobota history (the training data)
tests/                  pytest suite
```

### Tests

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest
```

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| `could not record the feeds (tokens in .env?)` | Set `DATA_SOURCE=endpoints` and the Cluj tokens in `.env`. |
| The forecast stays flat | Under *Analyze the data*, *How the forecasts work* says per horizon why there is no model (too few examples, or `ML_USE_MODEL=when_better` and it didn't beat "no change"). Record more history and run `scripts/train.py`. |
| Training is slow | Use the default `--mode continue`: saved models only learn the newer history. Only the first run downloads Murska Sobota's history in full; lower `SI_TRAIN_PAGES` to read less of it. |
| A new station or counter gets no forecast of its own | Continued models treat series they never saw as unknown: run `scripts/train.py --mode full`. |
| "The provider has not published any data for si_geo yet" | The Murska Sobota geo entities feed returns no data; pick another dataset. |
| Murska Sobota traffic shows an old date | The provider's traffic counters stopped publishing on 2 November 2026; the app says so and analyses the newest hours it has. |
| History disappeared after a reboot | It was in `/tmp`. Set `CACHE_DIR=data/cache` in `.env`. |
| Maps are grey or show plain dots | Map tiles need internet access; offline, the app draws the points without a background map. |
| `no docker or podman` | Install one of them, or use `--no-package`; the app runs without it. |
| Port 8080 is taken | `./run.sh --no-install --no-train --no-package --port 9000` |
