import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

CONFIG_DIR = Path("configs")
APP_YAML = CONFIG_DIR / "application.yaml"
DATA_YAML = CONFIG_DIR / "data.yaml"
ML_YAML = CONFIG_DIR / "ml.yaml"
MLFLOW_YAML = CONFIG_DIR / "mlflow.yaml"
API_YAML = CONFIG_DIR / "api.yaml"
LLM_YAML = CONFIG_DIR / "llm.yaml"

FILE_TO_KEY = {
    "application.yaml": "app",
    "data.yaml": "data",
    "ml.yaml": "ml",
    "mlflow.yaml": "mlflow",
    "api.yaml": "api",
    "llm.yaml": "llm",
}


class AppSettings(BaseModel, frozen=True):
    env: Literal["dev", "test", "prod"] = "dev"
    debug: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    timezone: str = "Europe/Paris"
    data_dir: Path = Path("data")


class DataSettings(BaseModel, frozen=True):
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    features_dir: Path = Path("data/features")
    predictions_dir: Path = Path("data/predictions")
    cache_dir: Path = Path(".cache/fastf1")
    season: int = 2026
    fastf1_cache_enabled: bool = True
    telemetry_downsample_hz: float = Field(default=1.0, ge=0.1, le=100.0)
    openf1_base_url: str = "https://api.openf1.org/v1"
    openf1_timeout_seconds: float = Field(default=30.0, ge=1.0, le=120.0)
    openf1_max_retries: int = Field(default=3, ge=0, le=10)
    openf1_retry_backoff_seconds: float = Field(default=1.0, ge=0.0)
    openf1_retry_backoff_max_seconds: float = Field(default=30.0, ge=0.0)
    openf1_rate_limit_rps: float = Field(default=2.5, ge=0.1, le=10.0)
    openf1_rate_limit_rpm: int = Field(default=25, ge=1, le=60)
    openf1_max_records: int = Field(default=200_000, ge=1)
    openf1_store_enabled: bool = True
    openf1_cache_max_age_hours: float | None = Field(default=24.0, ge=0.0)
    openf1_live_enabled: bool = False
    openf1_live_token: SecretStr | None = None
    weather_provider: Literal["open-meteo", "none"] = "open-meteo"
    # DATA-006: Raw Data Repository
    raw_store_enabled: bool = True
    raw_cache_max_age_hours: float | None = Field(default=24.0, ge=0.0)
    raw_parquet_compression: Literal["zstd", "snappy", "gzip", "none"] = "zstd"
    # DATA-007: Data Validation
    validation_enabled: bool = True
    validation_missing_values_strategy: Literal[
        "REPORT_ONLY", "FAIL_FAST", "IMPUTE_SESSION", "DROP_SESSION"
    ] = "REPORT_ONLY"
    validation_critical_fields: dict[str, list[str]] = Field(
        default_factory=lambda: {
            "laps": [
                "driver_number",
                "lap_number",
                "lap_duration",
                "duration_sector_1",
                "duration_sector_2",
                "duration_sector_3",
            ],
            "session_result": ["driver_number", "position", "dnf"],
            "weather": ["air_temperature", "track_temperature", "humidity"],
            "position": ["driver_number", "position"],
            "intervals": ["driver_number", "interval", "gap_to_leader"],
            "stints": ["driver_number", "stint_number", "compound"],
            "pit": ["driver_number", "lap_number", "pit_duration"],
        }
    )
    validation_missing_value_thresholds: dict[str, float] = Field(
        default_factory=lambda: {
            "laps": 0.05,
            "session_result": 0.0,
            "weather": 0.5,
            "position": 0.05,
            "intervals": 0.05,
            "stints": 0.1,
            "pit": 0.1,
        }
    )
    validation_temporal: dict[str, float] = Field(
        default_factory=lambda: {
            "max_lap_time_seconds": 300.0,
            "min_lap_time_seconds": 40.0,
            "max_sector_time_seconds": 120.0,
            "min_sector_time_seconds": 10.0,
        }
    )
    validation_session_order: list[str] = Field(
        default_factory=lambda: [
            "Practice 1",
            "Practice 2",
            "Practice 3",
            "Sprint Qualifying",
            "Sprint Shootout",
            "Sprint",
            "Qualifying",
            "Race",
        ]
    )


class MLSettings(BaseModel, frozen=True):
    champion_model: Literal["xgboost", "lightgbm", "dummy"] = "xgboost"
    feature_version: str = "v1"
    dataset_version: str = "v1"
    random_state: int = 42
    test_seasons: list[int] = Field(default_factory=lambda: [2023, 2024])
    walk_forward_splits: int = 3


class MLFlowSettings(BaseModel, frozen=True):
    tracking_uri: str = "http://localhost:5000"
    registry_uri: str | None = None
    experiment_training: str = "f1_prediction_training"
    experiment_backtesting: str = "f1_prediction_backtesting"
    experiment_inference: str = "f1_prediction_inference"
    registry_model_name: str = "f1-race-predictor"
    champion_alias: str = "champion"


class APISettings(BaseModel, frozen=True):
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    reload: bool = False
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:8501"])


class LLMSettings(BaseModel, frozen=True):
    provider: Literal["openai", "anthropic", "mistral", "none"] = "mistral"
    model: str = "mistral-7b-instruct-v0.1"
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2000, ge=1)
    enabled: bool = False
    api_key: SecretStr | None = None


def _dotenv_keys(env_file: Path = Path(".env")) -> set[str]:
    """Clés définies dans le fichier .env (sans dépendance externe)."""
    keys: set[str] = set()
    if not env_file.exists():
        return keys
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name = line.split("=", 1)[0].strip().strip("'\"")
        if name:
            keys.add(name.upper())
    return keys


def _filter_yaml_overridden_by_env(data: dict[str, Any]) -> dict[str, Any]:
    """Retire du dict YAML les feuilles surchargées par ENV ou .env.

    Pourquoi : `cls(**data)` passe le YAML en `init`, qui est prioritaire
    sur ENV dans pydantic-settings. Sans filtre, ENV ne gagnerait jamais.
    On laisse donc ENV/.env fournir ces champs en les retirant du YAML.
    """
    environ_upper = {k.upper() for k in os.environ}
    dotenv_upper = _dotenv_keys()
    overridden = environ_upper | dotenv_upper
    filtered: dict[str, Any] = {}
    for section, values in data.items():
        section_upper = f"F1_{section}".upper()
        if not isinstance(values, dict):
            if section_upper in overridden:
                continue
            filtered[section] = values
            continue
        kept = {
            field: value
            for field, value in values.items()
            if f"{section_upper}__{str(field).upper()}" not in overridden
            and section_upper not in overridden
        }
        filtered[section] = kept
    return filtered


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="F1_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
    app: AppSettings = Field(default_factory=AppSettings)
    data: DataSettings = Field(default_factory=DataSettings)
    ml: MLSettings = Field(default_factory=MLSettings)
    mlflow: MLFlowSettings = Field(default_factory=MLFlowSettings)
    api: APISettings = Field(default_factory=APISettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)

    @classmethod
    def from_yaml(cls, config_dir: Path = CONFIG_DIR) -> "Settings":
        """
        Fusionne configs/*.yaml (optionnels) + ENV F1_* (prioritaires)
        """
        data: dict[str, Any] = {}
        for filename, key in FILE_TO_KEY.items():
            p = config_dir / filename
            if not p.exists():
                continue
            try:
                loaded = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            except yaml.YAMLError as e:
                raise ValueError(f"YAML invalide: {p}: {e}") from e
            data[key] = loaded
        return cls(**_filter_yaml_overridden_by_env(data))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_yaml()


def reload_settings() -> Settings:
    """
    Recharger les paramètres depuis les fichiers YAML et les variables d'environnement.
    """
    get_settings.cache_clear()
    return get_settings()
