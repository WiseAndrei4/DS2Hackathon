from typing import Literal
"""Runtime configuration, read from environment variables.

In the cluster, CONT injects these through the module's ConfigMap
(values.yaml -> `config:` block -> envFrom). Locally, use a `.env` file.
"""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- Data source ---------------------------------------------------------
    # "endpoints" -> the pilot feeds on the hackathon data planes: Cluj-Napoca (RO)
    #                and Murska Sobota (SI) (default)
    # "connector" -> pull data through the DS2 (Eclipse EDC) connector
    # "local"     -> read files from SAMPLES_DIR (offline development)
    data_source: str = "endpoints"
    samples_dir: Path = Path(__file__).resolve().parent.parent / "samples"

    # --- DS2 connector (consumer side, our own IDT) --------------------------
    # In-cluster: http://ds2controlplane.<namespace>:8081/api/management
    # Via ingress: https://ds2controlplane.<org-domain>/api/management
    connector_management_url: str = "http://ds2controlplane:8081/api/management"
    # The v21 connector chart uses WEB_HTTP_MANAGEMENT_AUTH_TYPE=tokenbased.
    connector_api_key: str | None = None
    connector_api_key_header: str = "X-Api-Key"
    # Fallbacks when a contract agreement doesn't tell us where the provider is.
    provider_dsp_url: str | None = None  # e.g. https://ds2controlplane.<provider>/api/dsp
    provider_id: str | None = None
    transfer_type: str = "HttpData-PULL"
    transfer_timeout_s: float = 120.0
    transfer_poll_interval_s: float = 2.0
    connector_verify_tls: bool = True

    # --- Hackathon data plane (DATA_SOURCE=endpoints) ------------------------
    # The pilot datasets our connector already acquired. Each one is served at
    # the same data plane URL; the access token decides which dataset you get.
    dataplane_url: str = "https://ds2dataplane.idt.transilvaniait.ro/api/public"
    vehicles_token: str | None = None   # live public transport vehicle positions
    bikes_token: str | None = None      # bike-sharing stations
    parking_token: str | None = None    # car park occupancy
    air_token: str | None = None        # daily PM10, city average (a history the provider keeps)
    # Slovenia pilot: Murska Sobota, on its own data plane. These datasets are
    # historical (hourly) or reference lists, not live snapshots, so no history is
    # recorded for them. Paged feeds are read newest first, SI_PAGE_SIZE rows per
    # page (the provider allows up to 1000), SI_MAX_PAGES pages at most.
    si_dataplane_url: str = "https://ds2dataplane.ds2b.murska-sobota.si/api/public"
    si_traffic_token: str | None = None      # traffic counts per counter, hourly
    si_air_token: str | None = None          # air quality per station (PM, O3, NO2)
    si_geo_token: str | None = None          # geo entities (the provider returned no data as of 2026-12-03)
    si_bikes_token: str | None = None        # bike hire docking stations
    si_streets_token: str | None = None      # streets and the settlement they belong to
    si_districts_token: str | None = None    # city districts
    si_settlements_token: str | None = None  # settlements of the municipality
    si_page_size: int = 1000
    si_max_pages: int = 5
    # Training (scripts/train.py) reads deeper: up to this many pages per feed
    # (traffic: ~14 days per page, air: ~3 days per page).
    si_train_pages: int = 30
    endpoint_timeout_s: float = 30.0
    live_ttl_s: float = 60.0            # how long a live snapshot is reused
    poll_interval_s: float = 300.0      # background snapshots for history; 0 = off
    history_max_snapshots: int = 2016   # 7 days at 5 min

    # --- Analysis -----------------------------------------------------------
    max_rows: int = 200_000
    anomaly_contamination: float = 0.02

    # --- ML -----------------------------------------------------------------
    # Trained models, written by `python scripts/train.py` and loaded by the server.
    model_dir: Path = Path(__file__).resolve().parent.parent / "models"
    # false: the server never fits a model; it uses MODEL_DIR (or "no change" until
    # there is a model). true: it also retrains on its own every 30 min.
    ml_auto_train: bool = False
    # always: a trained XGBoost model is used even when, on the short history, it does not
    #         beat "no change" (its measured error is still shown next to the baseline).
    # when_better: only use it when it beats "no change" on the held-out recent data.
    ml_use_model: Literal["always", "when_better"] = "always"
    # Fewest examples (one series at one snapshot with a known value h minutes later) to fit a horizon.
    ml_min_rows: int = 30

    # --- Cache --------------------------------------------------------------
    cache_dir: Path = Path("/tmp/ds2insight-cache")


@lru_cache
def get_settings() -> Settings:
    return Settings()
