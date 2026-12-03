# DS2 Insight Agent: write-up

**DS2 hackathon project · Romania pilot: Cluj-Napoca mobility**

## The problem

DS2 moves data between data spaces, but what arrives is raw. Cluj-Napoca's mobility feeds are a good example. The vehicle feed is ~420 GPS records with GTFS type codes and Unix-style timestamps. The bike feed has Romanian field names like `nr_porti_cu_bicicleta`. The car-park feed nests reserved zones in dotted keys such as `detalii.in15min`. A commuter cannot tell from this where to park. A city officer cannot tell where a bus lane would help.

The challenge: an agent that sits next to the data and adds the meaning.

## The agent

DS2 Insight Agent runs as one container in the DS2 IDT and does four things:

1. **Retrieves** the three Cluj datasets the consumer connector acquired: public transport vehicles, bike-sharing stations and car parks. It reads them either directly from the provider's data plane, or through the EDC connector (agreement → transfer → EDR → data plane).
2. **Cleans and checks** them. It recognises each feed by its columns, gives the fields plain English names, converts codes and units, and derives useful fields (occupancy %, minutes until a car park is full, whether a vehicle is moving, stopped or offline). It then scores data quality from 0 to 100, listing every problem it finds.
3. **Adds meaning** with models:
   - forecasts for 15, 30 and 60 minutes ahead: bikes per station, free spaces per car park, bus speed per area
   - planning suggestions: where to add bike stations, which corridors need a bus or bike lane, which areas lack public transport, which car parks need a mobility hub
4. **Explains it** in a web app, for four audiences (anyone, commuter, city officer, data engineer). Nine explanation topics each come with charts and maps, and every number is computed from the data or the trained models.

Everything runs inside the container. There is no external AI service, so no data leaves the data space for an explanation to be written.

## A look at the live data

These findings come from one run on 3 December 2026, just after midday local time. They show the kind of output the agent produces; the numbers change with every snapshot.

- **Parking.** 601 of 1,777 spaces were free (66% occupied) across the 6 car parks that report live data; 3 more send no data. Parcare Unirii (100%) and Parcare Mihai Viteazul (99%) were full. At the last 15 minutes' rate, Mihai Viteazul would have been full in about 8 minutes. Park & Ride had 503 free spaces.
- **Bikes.** 236 bikes were available across 29 active stations, with 320 free docks. **34 docks were out of service**, most at 21 decembrie BRD (6), Piata Ion Agarbiceanu (4) and Biblioteca Centrala (3): a maintenance list.
- **Traffic.** Grouping vehicle positions into ~1 km areas shows where public transport crawls. South of Primaverii, about 19 vehicles on 16 lines averaged 3 km/h, 79% slower than the city-wide 14 km/h. That corridor is the agent's top suggestion for a bus-priority or protected bike lane.
- **Planning.** The suggestions combine all three feeds:
  - five new bike-station sites where demand is likely but the nearest station is far away
  - five slow corridors for lanes
  - Parcare Unirii and Mihai Viteazul as mobility hubs: full in 95–100% of recorded snapshots, with a bike station close by and up to 31 lines within 1 km

## How the forecasts work, and how well

Every 5 minutes the agent records a snapshot of each feed. For traffic it keeps only per-area totals, so a week of history stays small. A training step (`run.sh` or `scripts/train.py`) fits one gradient-boosted tree model per feed and horizon. Each model predicts the *change* from now, using:
- how the value moved over the last 15, 30 and 60 minutes
- time of day and week
- the place itself (which station, car park or area, its capacity, distance to the centre)
- feed-specific signals, such as cars in and out of a car park

Each model is checked the way a forecast is actually used: trained on the older 80% of the history and scored on the newest 20%, against the simplest rival, "nothing changes". Both errors are shown in the app.

The models below were trained on **about 2 hours of history** (10:20–12:16 UTC on 3 December 2026), which is all the data recorded during the hackathon:

| Forecast | Horizon | Model error | "No change" error | Result |
|---|---|---|---|---|
| Free spaces per car park | 15 min | 1.77 spaces | 1.83 | **4% better** |
| Free spaces per car park | 30 min | 4.83 spaces | 5.17 | **7% better** |
| Bus speed per area | 30 min | 9.89 km/h | 10.25 | **4% better** |
| Bus speed per area | 15 min | 9.71 km/h | 9.05 | 7% worse |
| Bikes per station | 15 / 30 min | 0.03 / 0.05 bikes | 0.00 / 0.03 | no better: almost no bikes moved in the test window |
| all three | 60 min | not measured | | the history is too short to keep an hour-long test period |

What the car-park model relies on most is the cars entering and leaving in the last 5–15 minutes: the model has learned that inflow now means fewer free spaces soon. Over two midday hours, "nothing changes" is a strong rival. Bikes barely moved, and bus speed swings from one 5-minute snapshot to the next. With days of history the models can learn the morning and evening peaks, which is where a forecast pays off. The app is honest about this: every forecast shows its measured error next to "no change", and says when the error can't be measured yet.

The bike-station site model ranks candidate places by expected use. It is cross-validated on the 29 existing stations: R² 0.47, rank correlation +0.22. That is better than chance but modest, so the app presents its picks as a coverage map to examine, not a final answer.

## How it covers the hackathon themes

| Theme | What the agent does |
|---|---|
| **Data retrieval** | EDC Management API v3 flow (agreements, transfer, EDR, data plane pull), plus direct data plane access with per-dataset tokens. Tested end to end against a fake EDC. |
| **Data normalization** | Recognises the feed; renames fields to plain English; decodes GTFS vehicle types; parses dates, decimal commas and `N/A`/`-999`; flattens nested car-park zones. The cleaned data can be downloaded as CSV. |
| **Data quality checks** | Missing values (telling expected gaps from real ones), duplicates, physically impossible values, stale or offline sensors, time gaps. Gives a 0–100 score. |
| **Data addition (meaning)** | Forecasts, planning suggestions, unusual records, trends and daily patterns; summaries for each audience; nine explanation topics with charts and maps. |

## Design choices

- **No language model.** Explanations are built from the computed findings, so every number in the text is exact and nothing is made up. They also work offline and inside a closed data space.
- **Honest models.** A forecast is always compared with "no change", and the comparison is shown. With `ML_USE_MODEL=when_better` the agent only uses a model that wins.
- **Training is explicit.** The server only loads trained models; fitting happens in `run.sh` / `scripts/train.py`, or on request (`POST /api/ml/train`). The deployment stays predictable.
- **One command.** `./run.sh` installs, records, trains, packages the Marketplace image and chart, and serves the app.

## Limitations

- **Short history.** Two hours can't teach rush hours. The forecasts get better with every day of recorded snapshots.
- **No street names in the vehicle feed.** Busy and slow places are ~1 km areas, named after the nearest bike station or car park.
- **Planning suggestions are a starting point,** not a decision. The rules are transparent and the site model is modest; they show where to look.
- **Three car parks send no live occupancy,** so they are missing from the parking totals and forecasts.

## Next steps

- Keep the recorder running for a week and retrain, so the models learn the daily and weekly rhythm.
- Add weather and events as forecast inputs.
- Add the Greek and Slovenian pilot datasets: the cleaning, quality and explanation layers are generic, and only feed recognition is Cluj-specific.
- Add alerts, for example "Parcare Unirii will be full in 10 minutes" or "station X will run out of bikes".
