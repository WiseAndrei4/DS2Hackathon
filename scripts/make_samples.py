"""Generate SYNTHETIC placeholder datasets in samples/.

These are not pilot data. They imitate the messiness of real data-space
exports (decimal commas, sentinel values, mixed spellings, gaps, anomalies)
so the pipeline can be developed before the real DS2 datasets are available.
Run: python scripts/make_samples.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "samples"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(42)


def meta(name, title, description):
    (OUT / f"{name}.meta.json").write_text(json.dumps(
        {"title": title, "description": description, "synthetic": True}, indent=2, ensure_ascii=False))


# 1. Agriculture sensors (CSV, ';' separator, decimal commas, -999 sentinels)
t = pd.date_range("2026-04-01", periods=24 * 90, freq="h")
fields = ["Field A", "field a", "Field B", "Field C"]
day = np.sin(2 * np.pi * (t.hour - 9) / 24)
temp = 18 + 0.06 * np.arange(len(t)) / 24 + 7 * day + rng.normal(0, 1.2, len(t))
rain = np.where(rng.random(len(t)) < 0.04, rng.gamma(2, 3, len(t)), 0)
moist = np.clip(35 - 0.08 * np.arange(len(t)) / 24 * 3 + np.convolve(rain, np.ones(48), "same") * 0.4
                - 0.3 * (temp - 18) + rng.normal(0, 1.5, len(t)), 2, 70)
df = pd.DataFrame({
    "Timestamp": t.strftime("%d/%m/%Y %H:%M"),
    "Parcel": rng.choice(fields, len(t), p=[.3, .05, .35, .3]),
    "AirTemp_C": temp.round(2),
    "SoilMoisture (%)": moist.round(1),
    "Rainfall[mm]": rain.round(1),
    "Leaf wetness": rng.choice(["yes", "no", "Yes"], len(t), p=[.2, .7, .1]),
})
df.loc[rng.choice(len(df), 40, replace=False), "SoilMoisture (%)"] = -999
df.loc[rng.choice(len(df), 6, replace=False), "AirTemp_C"] = 85.0  # faulty sensor spikes
df.loc[1000:1060, "AirTemp_C"] = np.nan  # outage
df = pd.concat([df, df.sample(15, random_state=1)])
for c in ("AirTemp_C", "SoilMoisture (%)", "Rainfall[mm]"):
    df[c] = df[c].map(lambda v: "" if pd.isna(v) else str(v).replace(".", ","))
df.to_csv(OUT / "agri_sensors_synthetic.csv", sep=";", index=False)
meta("agri_sensors_synthetic.csv", "Farm sensors (synthetic)",
     "SYNTHETIC hourly air temperature, soil moisture and rainfall per parcel, shaped like an agriculture pilot export.")

# 2. City air quality (nested JSON, like an API response)
t2 = pd.date_range("2026-01-01", periods=24 * 60, freq="h")
stations = {"Center": (46.051, 14.506), "Industrial zone": (46.070, 14.540), "Park": (46.055, 14.470)}
records = []
for name, (lat, lon) in stations.items():
    base = {"Center": 28, "Industrial zone": 40, "Park": 15}[name]
    rush = 12 * (np.exp(-((t2.hour - 8) ** 2) / 4) + np.exp(-((t2.hour - 17) ** 2) / 4))
    weekend = np.where(t2.day_of_week >= 5, 0.6, 1.0)
    pm10 = np.clip((base + rush) * weekend + rng.normal(0, 4, len(t2)), 1, None)
    no2 = np.clip(0.9 * pm10 + rng.normal(0, 5, len(t2)), 1, None)
    for i, ts in enumerate(t2):
        if rng.random() < 0.01:
            continue
        records.append({"station": {"name": name, "lat": lat, "lon": lon},
                        "observedAt": ts.isoformat() + "Z",
                        "pm10_ugm3": round(float(pm10[i]), 1), "no2_ugm3": round(float(no2[i]), 1),
                        "status": "valid" if rng.random() > .02 else "N/A"})
(OUT / "city_air_quality_synthetic.json").write_text(json.dumps({"meta": {"source": "synthetic"}, "data": {"observations": records}}))
meta("city_air_quality_synthetic.json", "City air quality (synthetic)",
     "SYNTHETIC hourly PM10 and NO2 from three monitoring stations, shaped like a smart-city pilot API.")

# 3. Municipal energy use (CSV, comma, thousands separators)
months = pd.date_range("2023-01-01", "2026-10-01", freq="MS")
bld = ["Town hall", "School no. 1", "School no. 2", "Sports hall", "Library"]
rows = []
for b in bld:
    size = rng.uniform(0.5, 2.0)
    for m in months:
        heat = 1 + 0.8 * np.cos(2 * np.pi * (m.month - 1) / 12)
        kwh = size * 20000 * heat * (1 - 0.004 * (m - months[0]).days / 30) + rng.normal(0, 800)
        rows.append({"Month": m.strftime("%Y-%m"), "Building": b, "Energy_kWh": f"{kwh:,.0f}",
                     "Cost_EUR": round(kwh * rng.uniform(0.17, 0.22), 2), "Occupancy_pct": f"{rng.uniform(30, 95):.0f}%"})
pd.DataFrame(rows).to_csv(OUT / "municipal_energy_synthetic.csv", index=False)
meta("municipal_energy_synthetic.csv", "Public building energy use (synthetic)",
     "SYNTHETIC monthly electricity and heating use of municipal buildings.")
print("samples written to", OUT)
