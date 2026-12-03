# DS2 Insight Agent

An agent for the DS2 hackathon. It reads the three Cluj-Napoca mobility feeds (public transport vehicles, bike-sharing stations, car parks), cleans them, forecasts how they change with XGBoost, and recommends where new bike stations, bus/bike lanes and public transport stops should go. Everything runs in the container; there is no external AI service. It covers all four hackathon themes:

| Theme | Where |
|---|---|
| Data retrieval | `app/connector/edc_client.py`, `app/sources/connector_source.py`: agreements → transfer → EDR → data plane |
| Data normalization | `app/analysis/normalize.py`: units from column names, decimal commas, `N/A`/`-999`, day-first dates, category spelling. Cleaned data is at `GET /api/datasets/{id}/normalized.csv` |
| Data quality checks | `app/analysis/quality.py`: missing values, duplicates, plausible physical ranges, future dates, time gaps. Gives a 0–100 score |
| Data addition (meaning) | `app/ml/` (XGBoost forecasts and planning models), `app/analysis/insights.py` (anomalies, trends, seasonality), `app/explain/` (local summaries and Q&A) |

## Data: Cluj-Napoca mobility (Romania pilot)

`DATA_SOURCE=endpoints` reads the three datasets our connector acquired, straight from the provider data plane (`Authorization: <token>`, one token per dataset):

| Dataset id | What | Agent adds |
|---|---|---|
| `vehicles` | live GPS of buses, trolleybuses, trams (~420) | mode names, minutes since last report, moving/stopped/offline, in service, accessibility share, busiest routes |
| `bikes`, `bikes@history` | bike-sharing stations (~40) | English fields, fill %, empty/full/offline stations, docks out of service |
| `parking`, `parking@history` | car parks (~9) | occupancy %, net inflow, minutes until full, full/almost full, best options, special zones |

Live feeds are snapshots, so trend/seasonality are skipped there. For time-series ML, the agent records a snapshot every `POLL_INTERVAL_S` (default 5 min, kept 7 days in `/data/cache/history`). The `@history` datasets then show daily patterns, trends and anomalies over time.

The domain layer (`app/analysis/domain.py`) recognises a feed by its columns, so the same logic applies if the data comes through the EDC connector instead.

## How it works

```
DS2 connector (EDC)            this container
───────────────────            ─────────────────────────────────────────────────────────
contract agreements ──► list   ingest.py      bytes → DataFrame (CSV/JSON/JSON-LD/GeoJSON/XLSX/Parquet/XML)
transfer (HttpData-PULL) ──►   normalize.py   repair types, units, nulls, dates
EDR (endpoint + token) ──►     profiler.py    semantic types (timestamp, geo, categorical…)
provider data plane ──► bytes  quality.py     checks + score
                               insights.py    IsolationForest anomalies, trends, seasonality,
                                              Spearman correlations, segment differences
                               ml/forecast.py XGBoost: bikes / free spaces / bus speed in 15-30-60 min
                               ml/planning.py XGBoost site model + rules: where to build what
                               narrator.py    rule-based summary for a persona
                               qa.py          TF-IDF intent classifier -> answer computed from data + models
```

**AI/ML approach** (all local: XGBoost + scikit-learn, no LLM)

| Model | Predicts | Learns from | Checked against |
|---|---|---|---|
| Forecast, one XGBoost regressor per horizon (15/30/60 min) per feed | change in bikes at each station, free spaces at each car park, public transport speed in each ~1 km area | lags (last 15/30/60 min), time of day and week (cyclic), series id, capacity, distance to centre, car flows in/out | "no change" on the most recent 20% of the history (time-ordered holdout); only used where it beats it |
| Bike station site model (XGBoost) | bikes taken + returned per hour at a place | public transport vehicles/routes/speed nearby, car park pressure, nearby stations, distance to centre | 5-fold CV on existing stations (R², Spearman rank correlation) |
| Lane corridors | areas where many vehicles on many routes are persistently slow → bus priority / protected bike lane | traffic history | — (transparent rule) |
| Public transport gaps | busy bike stations / car parks with few buses or trams nearby → new stop or route extension | measured demand vs. transit supply percentiles | — (transparent rule) |
| Mobility hubs, rebalancing | car parks often full; stations the forecast says will run empty/full | parking history; bike forecast | — |

Unsupervised analysis on any dataset: Isolation Forest anomalies, trend tests, seasonality, correlations. Questions are answered by a small TF-IDF + logistic-regression intent classifier (English and Romanian); the numbers in an answer come from the data and the models.

### Training (you run it; the server never fits on its own)

```bash
python scripts/collect.py              # record a snapshot of each feed every 5 min (or let the server do it)
python scripts/train.py                # fit every model on the recorded history -> models/*.joblib
python scripts/train.py --feeds parking --no-sites
```

History is in `<CACHE_DIR>/history/<feed>.jsonl` (one snapshot per line). Forecasts need a few hours of history to beat "no change" and a few days to learn daily patterns; the site model needs at least 1 h of bike history and 12 stations. `train.py` prints each model's error vs. the baseline. A running server reloads changed model files on its next request. Without a model file, forecasts assume "no change" and new stations are ranked by a heuristic; the model cards say so.

**Short history.** With `ML_USE_MODEL=always` (the default), a horizon is fitted from 30 examples (`ML_MIN_ROWS`), and the XGBoost model is used even when, on the held-out recent data, it does not beat "no change". The model card and the findings still show its error next to the baseline, so nothing is overstated. `ML_USE_MODEL=when_better` keeps a model only when it beats "no change". History is kept in `CACHE_DIR` (`data/cache` in `.env.example`); the default `/tmp/ds2insight-cache` is cleared on reboot.

In a deployed container, `POST /api/ml/train` does the same on the history the container recorded. `ML_AUTO_TRAIN=true` makes the server retrain every 30 min instead (off by default).

## Run locally: one command

```bash
./run.sh            # install -> record the feeds -> train -> package .tar/.zip -> serve on http://127.0.0.1:8080
```

| Step | What it does | Skip / change with |
|---|---|---|
| 1. install | creates `.venv`, installs `requirements.txt`; creates `.env` from `.env.example` if missing | `--no-install` |
| 2. collect | records one snapshot of each feed (`scripts/collect.py --once`); the running app keeps recording | `--collect 60` records for 60 min first |
| 3. train | `scripts/train.py`: fits every model on the recorded history -> `models/*.joblib` | `--no-train` |
| 4. package | `dist/ds2insightagent.tar` (container image, docker or podman) and `dist/ds2insight.zip` (Helm chart, tokens from `.env`) | `--no-package` |
| 5. serve | `uvicorn app.main:app` on port 8080 | `--port 9000`, `--no-serve` |

`./run.sh --no-install --no-train --no-package` just starts the app. Tests: `.venv/bin/pip install -r requirements-dev.txt && .venv/bin/pytest`.

The files in `samples/` are **synthetic**, generated by `scripts/make_samples.py`. They copy the messiness of real exports so the pipeline can be built now. They are not DS2 pilot data.

## Switching to the real pilot datasets

1. Set `DATA_SOURCE=connector` and `CONNECTOR_MANAGEMENT_URL` (in-cluster: `http://ds2controlplane.<ns>:8081/api/management`; the v21 chart's management API is on port 8081, path `/api/management`).
2. Set `CONNECTOR_API_KEY` if the management API needs a token. The v21 chart sets `WEB_HTTP_MANAGEMENT_AUTH_TYPE=tokenbased`, but the DS2 guide says the API is currently unsecured.
3. `GET /api/connector/agreements` shows the raw agreements. Each agreement is listed as a dataset.
4. If transfers fail because the provider address is unknown, set `PROVIDER_DSP_URL`.

The endpoint paths follow EDC Management API v3 (`/v3/contractagreements/request`, `/v3/transferprocesses`, `/v3/edrs/{id}/dataaddress`). The DS2 docs list the connector swagger as "TBD". If the deployed connector differs, every path is in `edc_client.py`. `tests/test_connector.py` runs the whole flow against a fake EDC.

## Package and ship (hackathon Marketplace)

`./run.sh` builds both files (step 4); `./run.sh --no-serve` stops after packaging.

It builds `ds2insightagent:<appVersion>` for linux/amd64, exports it with `save`, and zips `chart/ds2insight/` with the data plane tokens taken from `.env`. The chart in git keeps them empty. The image includes whatever is in `models/`, which is why training runs before packaging. Upload both files to the DS2 Module Marketplace, then ask the organisers to deploy. URL: `https://ds2insightagent.hackathon.ds2.icelab.cloud`.

Chart: `app.port` 8080 (container), `service.port` 8080, `image.name`/`tag` = `ds2insightagent`/`1.1.0` (bump `appVersion` in `Chart.yaml` and `image.tag` in the template together).

**Before uploading:** compare `chart/ds2insight/templates/ds2insightagent.yaml` with the organisers' `chart/hackathonmodule` template. It uses `ds2modulebase4`; if the template uses another base chart, change only `spec.chart` and keep `values`. The base chart pulls the image as `<registry>/ds2-eu/mkt-ds2insight/ds2insightagent:<tag>` (`module.name` = `ds2insight`).

## API

| Method | Path | |
|---|---|---|
| GET | `/` | Web UI |
| GET | `/health` | Status, data source, feeds with ML |
| GET | `/api/datasets` | Datasets (local files or connector agreements) |
| POST | `/api/datasets/{id}/analyze` | `{"persona": "general\|commuter\|city_officer\|data_engineer"}` → full report |
| GET | `/api/datasets/{id}/topics` | explanations available for this dataset (the "Explain…" buttons) |
| POST | `/api/datasets/{id}/explain` | `{"topic": "overview\|fields\|quality\|findings\|anomalies\|now\|forecast\|planning\|models", "persona": "..."}` → thorough plain-language explanation |
| POST | `/api/datasets/{id}/ask` | `{"question": "...", "persona": "..."}` → answer computed locally (not used by the UI) |
| GET | `/api/forecast/{vehicles\|bikes\|parking}` | 15/30/60 min forecasts + model cards |
| GET | `/api/plan` | New bike stations, lanes, public transport gaps, mobility hubs, rebalancing |
| GET | `/api/ml/status` | History per feed, when each model was trained |
| POST | `/api/ml/train?feeds=...&sites=true` | Fit and save the models (explicit) |
| GET | `/api/datasets/{id}/normalized.csv` | Cleaned data |
| POST | `/api/datasets/{id}/refresh` | Drop caches / re-run the transfer |
| GET | `/api/connector/agreements` | Raw agreements (connector mode) |
