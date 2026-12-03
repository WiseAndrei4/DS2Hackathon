# DS2 Insight Agent: write-up

**DS2 hackathon project · Romania pilot: Cluj-Napoca · Slovenia pilot: Murska Sobota**

## The problem

DS2 moves data between data spaces, but what arrives is raw. The two pilots used here show how raw:

- **Cluj-Napoca.** The vehicle feed is ~420 GPS records with GTFS type codes and Unix-style timestamps. The bike feed has Romanian field names like `nr_porti_cu_bicicleta`. The car-park feed nests reserved zones in dotted keys such as `detalii.in15min`. The air quality feed is one row per day, with the pollutant in a `type` column, the value as text, and timestamps whose offset changes with summer time.
- **Murska Sobota.** Traffic and air quality are long hourly histories served 1,000 rows a page. Counters and stations are bare numbers (`entity_id: 5426`). Some air sensors report at uneven moments, and a few send impossible values (PM10 of 6,630 µg/m³). The registers use Slovenian field names (`naziv`, `naselje`, `ulice`), and the geo entities feed that would place all of this on a map is empty.

A commuter cannot tell from this where to park, or whether it is safe to run outside. A city officer cannot tell where a bus lane or a bike station would help.

The challenge: an agent that sits next to the data and adds the meaning.

## The agent

DS2 Insight Agent runs as one container in the DS2 IDT and does four things:

1. **Retrieves** the pilot datasets the consumer connector acquired: four from Cluj-Napoca (public transport vehicles, bike-sharing stations, car parks, air quality) and seven from Murska Sobota (traffic counts, air quality, bike hire docks, streets, settlements, city districts, geo entities). It reads them directly from each provider's data plane with per-dataset tokens, or through the EDC connector (agreement → transfer → EDR → data plane). The app switches between the two cities.
2. **Cleans and checks** them. It recognises each feed by its columns, gives the fields plain English names, converts codes and units, reshapes long tables, drops impossible readings, and derives useful fields: occupancy %, minutes until a car park is full, whether a vehicle is moving, stopped or offline, the municipality of a bike dock, the type of a street. It then scores data quality from 0 to 100, listing every problem it finds, including data the provider has stopped publishing.
3. **Adds meaning** with models and comparisons:
   - forecasts: for Cluj, bikes per station, free spaces per car park and bus speed per area, 15, 30 and 60 minutes ahead; for Murska Sobota, vehicles per hour at each traffic counter and PM10 at each air station, 1, 3 and 6 hours ahead
   - "right now" against what is normal: each traffic counter against the usual count for that weekday and hour, each air station on the European Air Quality Index with health advice, EU limit and WHO guideline days
   - planning suggestions: for Cluj, where to add bike stations, which corridors need a bus or bike lane, which areas lack public transport and which car parks need a mobility hub; for Murska Sobota, bike stations for the settlements without one, rush-hour measures, and clean-air measures where PM10 breaks the EU limit most often
   - joins between datasets: Murska Sobota's bike docks matched to its street and settlement registers show which places the bike network reaches
4. **Explains it** in a web app, for four audiences (anyone, commuter, city officer, data engineer). There are two views. *What is this data?* covers what it records, every field and how reliable it is. *Analyze the data* covers right now, the forecast, what to build, everything else that stands out, unusual records and how the forecasts work. Each section has its own charts (and maps where the data has coordinates), and every number is computed from the data or the trained models.

Everything runs inside the container. There is no external AI service, so no data leaves the data space for an explanation to be written.

## A look at the data

These findings come from runs on 3 December 2026. They show the kind of output the agent produces; the numbers change with every snapshot.

### Cluj-Napoca

- **Parking.** 601 of 1,777 spaces were free (66% occupied) across the 6 car parks that report live data; 3 more send no data. Parcare Unirii (100%) and Parcare Mihai Viteazul (99%) were full. At the last 15 minutes' rate, Mihai Viteazul would have been full in about 8 minutes. Park & Ride had 503 free spaces.
- **Bikes.** 236 bikes were available across 29 active stations, with 320 free docks. **34 docks were out of service**, most at 21 decembrie BRD (6), Piata Ion Agarbiceanu (4) and Biblioteca Centrala (3): a maintenance list.
- **Traffic.** Grouping vehicle positions into ~1 km areas shows where public transport crawls. South of Primaverii, about 19 vehicles on 16 lines averaged 3 km/h, 79% slower than the city-wide 14 km/h. That corridor is the agent's top suggestion for a bus-priority or protected bike lane.
- **Air quality.** 61 days of city-wide PM10, 26 September to 25 November. PM10 never broke the EU daily limit (50 µg/m³) and peaked at 45 µg/m³ on 12 November. It climbed month by month (10, 15 and 21 µg/m³ on average in September, October and November), as particle pollution does going into the heating season. The provider's newest value was 8 days old, and the agent says so.
- **Planning.** The suggestions combine the live feeds:
  - five new bike-station sites where demand is likely but the nearest station is far away
  - five slow corridors for lanes
  - Parcare Unirii and Mihai Viteazul as mobility hubs: full in 95–100% of recorded snapshots, with a bike station close by and up to 31 lines within 1 km

### Murska Sobota

- **Air quality.** At 14:00 local time on 3 December, station 5418 was *extremely poor* on the European Air Quality Index (PM2.5 88 µg/m³), five stations were *very poor* and three *poor*. The app shows the EEA advice with it: avoid physical activity outdoors. Over the 18 days read, PM10 broke the EU daily limit on 65 station-days, most often at station 5607 (10 of 18 days), and PM2.5 was above the WHO daily guideline on 77% of station-days. PM10 is highest around 22:00 and lowest around noon. The agent dropped 3 impossible readings (up to 6,630 µg/m³) as sensor faults before analysing.
- **Traffic.** The three counters' newest published hour is 2 November 2026; the agent flags that the provider stopped there. In the 24 hours up to it, 2,830 vehicles passed, 9% fewer than on a typical Monday. On weekdays the rush hours are at 09:00 and 12:00, and weekends carry 26% less traffic.
- **Traffic and air.** Over 2,097 hours where both histories overlap, PM10 does *not* rise with traffic: it averages 12 µg/m³ in the busiest quarter of traffic hours and 15 in the quietest (correlation −0.15). Together with the night-time peak, this points to home heating and still night air rather than traffic. So the agent's clean-air suggestions start with heating (old wood stoves, district heating).
- **Bike access.** The regional network has 21 docking stations with 196 docks in 9 municipalities. Joined with the registers, only 2 of the 12 settlements of the municipality of Murska Sobota have a station (the town itself 5, Rakičan 2). The largest without one are Bakovci (17 named streets), Černelavci (14), Krog (11) and Pušča (6), and these are the agent's suggested sites. Six smaller villages use house numbers only.

## How the forecasts work, and how well

Each forecast model is gradient-boosted trees (XGBoost), one per feed and horizon. It predicts the *change* from now, using:
- the value now and how it moved recently: the last 15, 30 and 60 minutes for Cluj; the last hour, the last 3 hours and since the same hour yesterday for Murska Sobota
- time of day and week
- the place itself (which station, car park, area, counter or air station; capacity and distance to the centre where known)
- feed-specific signals, such as cars in and out of a car park

The history comes from two places. Cluj's feeds are live, so the agent records a snapshot of each every 5 minutes; for traffic it keeps only per-area totals, so a week of history stays small. Murska Sobota's provider keeps a long hourly history itself, so training reads it (about a year of traffic and four months of air quality) and caches it locally.

Each model is checked the way a forecast is actually used: trained on the older 80% of the history and scored on the newest 20%, against the simplest rival, "nothing changes". Both errors are shown in the app.

**Training is incremental.** Trained models are saved and reused. A training run can *continue* them (the default), *retrain* them from scratch, or *keep* them as they are. Continuing keeps a model's trees and adds new ones learned only from the history since its last training. Only the newly published hours of the Murska Sobota history are downloaded. The final model of a full training also continues the measured one rather than being fitted a second time from scratch.

The current models:

| Forecast | History | Horizon | Model error | "No change" error | Result |
|---|---|---|---|---|---|
| Traffic per counter, Murska Sobota | ~30,000 hourly counts, Dec 2025 – Nov 2026 | 1 h | 6.5 vehicles/h | 9.0 | **28% better** |
| | | 3 h | 9.0 vehicles/h | 18.6 | **52% better** |
| | | 6 h | 8.8 vehicles/h | 29.8 | **70% better** |
| PM10 per station, Murska Sobota | ~22,000 hourly readings, Aug – Dec 2026 | 1 / 3 / 6 h | 8.4 / 10.9 / 13.7 µg/m³ | 7.5 / 10.8 / 13.7 | no better than "no change" |
| Free spaces per car park, Cluj | ~3 hours of snapshots | 15 min | 2.9 spaces | 3.8 | **24% better** |
| | | 30 / 60 min | 5.7 / 9.9 spaces | 4.6 / 9.2 | 25% / 8% worse |
| Bus speed per area, Cluj | ~3 hours | 15 / 30 min | 8.8 / 8.5 km/h | 9.3 / 8.8 | **5% / 3% better** |
| | | 60 min | 9.4 km/h | 8.5 | 10% worse |
| Bikes per station, Cluj | ~3 hours | 15–60 min | 0.03–0.07 bikes | 0.00 | no better: almost no bikes moved in the test window |

A year of history is what makes the traffic forecast work. Traffic has a strong daily rhythm the model learns (time of day is among what it looks at most), while "nothing changes" gets worse the further ahead it guesses. PM10 is different: it changes slowly, and what moves it is mostly weather (wind, temperature inversions), which is not among the inputs, so the model is no better than "no change" yet. The Cluj models were trained on the roughly 3 hours recorded during the hackathon (10:20–13:30 UTC on 3 December). Over midday, "nothing changes" is a strong rival: bikes barely moved, and bus speed swings from one 5-minute snapshot to the next. What the car-park model relies on most is the cars entering and leaving in the last 5–15 minutes: inflow now means fewer free spaces soon. The app is honest about all of this: every forecast shows its measured error next to "no change", and says when the error can't be measured yet.

The bike-station site model ranks candidate places in Cluj by expected use. Cross-validated on the 29 existing stations, it reaches a rank correlation of +0.31 (R² 0.26). That is better than chance but modest, so the app presents its picks as a coverage map to examine, not a final answer.

## How it covers the hackathon themes

| Theme | What the agent does |
|---|---|
| **Data retrieval** | EDC Management API v3 flow (agreements, transfer, EDR, data plane pull), plus direct access to two providers' data planes with per-dataset tokens. It reads paged histories newest first and caches them, so only new hours are downloaded. Tested end to end against a fake EDC and fake data planes. |
| **Data normalization** | Recognises 10 feeds by their columns; renames fields to plain English (Romanian and Slovenian names too); decodes GTFS vehicle types; parses dates (including offsets that change with summer time), decimal commas and `N/A`/`-999`; flattens nested car-park zones; reshapes long tables; splits "Municipality - Place" names; classifies street types. The cleaned data can be downloaded as CSV, and the app lists every cleaning step. |
| **Data quality checks** | Missing values (telling expected gaps from real ones), duplicates, physically impossible values (removed and counted), stale or offline sensors, a provider that stopped publishing, time gaps. Gives a 0–100 score. |
| **Data addition (meaning)** | Forecasts, comparisons with what is normal, air quality index bands and health advice, EU and WHO limits, planning suggestions, joins between datasets, unusual records, trends and daily patterns; summaries for each audience; two explanation views with charts and maps. |

## Design choices

- **No language model.** Explanations are built from the computed findings, so every number in the text is exact and nothing is made up. They also work offline and inside a closed data space.
- **Honest models.** A forecast is always compared with "no change", and the comparison is shown. With `ML_USE_MODEL=when_better` the agent only uses a model that wins, and keeps a saved model if continuing it made it worse.
- **Training is explicit and incremental.** The server only loads trained models. Fitting happens in `run.sh` / `scripts/train.py`, or on request (`POST /api/ml/train`), and continues the saved models unless asked to retrain. The deployment stays predictable and retraining stays fast.
- **One agent, any pilot.** Cleaning, quality, insights, forecasting and explanations are generic. A new pilot needs its feed recognition and, optionally, its own "right now" and planning views; Murska Sobota was added that way.
- **Two views, not nine buttons.** *What is this data?* and *Analyze the data*, each split into sections with their own charts; sections a dataset cannot support are left out.
- **One command.** `./run.sh` installs, records, trains (asking whether to continue, retrain or keep), packages the Marketplace image and chart, and serves the app.

## Limitations

- **Short Cluj history.** Three hours can't teach rush hours. The Cluj forecasts get better with every day of recorded snapshots.
- **No weather.** PM10 depends on wind and temperature inversions, which no pilot feed provides, so the air quality forecast does not beat "no change" yet.
- **Stale or empty provider data.** Murska Sobota's traffic counters stopped publishing on 2 November 2026, and its geo entities feed is empty, so there are no maps for Murska Sobota and districts can't be matched to streets or stations.
- **No street names in the Cluj vehicle feed.** Busy and slow places are ~1 km areas, named after the nearest bike station or car park.
- **Planning suggestions are a starting point,** not a decision. The rules are transparent and the site model is modest; they show where to look. In Murska Sobota, settlement size is measured by named streets, not population.
- **Three Cluj car parks send no live occupancy,** so they are missing from the parking totals and forecasts.

## Next steps

- Keep the Cluj recorder running for a week and continue the models, so they learn the daily and weekly rhythm.
- Add weather (wind, temperature, inversions) and events as forecast inputs; for PM10 this is the missing piece.
- Use Murska Sobota's geo entities as soon as the provider publishes them: maps, and districts matched to stations.
- Add the Greek pilot datasets the same way.
- Add alerts, for example "Parcare Unirii will be full in 10 minutes", "station X will run out of bikes" or "PM10 at station 5418 is expected to pass 50 µg/m³".
