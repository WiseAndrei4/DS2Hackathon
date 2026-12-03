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
    # "local"     -> read files from SAMPLES_DIR (works before the pilot datasets exist)
    # "connector" -> pull data through the DS2 (Eclipse EDC) connector
    data_source: str = "local"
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

    # --- AI layer -----------------------------------------------------------
    # Leave unset to run with the rule-based narrator only.
    anthropic_api_key: str | None = None
    llm_model: str = "claude-opus-5-5"
    llm_effort: str = "medium"
    llm_enabled: bool = True

    # --- Analysis -----------------------------------------------------------
    max_rows: int = 200_000
    anomaly_contamination: float = 0.02

    # --- Cache --------------------------------------------------------------
    cache_dir: Path = Path("/tmp/ds2insight-cache")


@lru_cache
def get_settings() -> Settings:
    return Settings()
