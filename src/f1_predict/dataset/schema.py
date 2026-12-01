from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

import pyarrow as pa
from pydantic import BaseModel, Field, field_validator, model_validator

DATASET_VERSION = "dataset_v1"
FEATURE_VERSION = "feature_v1"


def bump_dataset_version(current: str) -> str:
    """v1 -> v2, v2 -> v3, etc."""
    if current.startswith("v") and current[1:].isdigit():
        return f"v{int(current[1:]) + 1}"
    return "v2"


def bump_feature_version(current: str) -> str:
    if current.startswith("v") and current[1:].isdigit():
        return f"v{int(current[1:]) + 1}"
    return "v2"


class MainDatasetRow(BaseModel, frozen=True, extra="forbid"):
    """Ligne unique du dataset ML: 1 pilote × 1 GP"""

    # clé primaire
    season: int = Field(ge=1950, le=2100)
    round: int = Field(ge=1, le=30)
    driver_code: str = Field(min_length=3, max_length=3, pattern=r"^[A-Z]{3}$")

    # identifiant complémentaire
    driver_number: int | None = Field(default=None, ge=1, le=99)
    dataset_version: str = Field(default=DATASET_VERSION, min_length=1)
    feature_version: str = Field(default=FEATURE_VERSION, min_length=1)

    # --- Contexte course (statique au T0) ---
    grand_prix: str = Field(min_length=1)
    country: str = Field(min_length=1)
    circuit: str = Field(min_length=1)
    has_sprint: bool = False
    event_format: str = Field(default="conventional")
    race_start_utc: datetime
    race_end_utc: datetime
    prediction_timestamp: datetime
    session_state: str

    # --- Target (null pour inférence, renseigné pour historique POST_RACE) ---
    finishing_position: int | None = Field(default=None, ge=1, le=22)
    dnf: bool | None = None
    dns: bool | None = None
    dsq: bool | None = None
    podium: bool | None = None
    top5: bool | None = None
    winner: bool | None = None

    # --- Features statiques pilote (calculées par FE-001) ---
    driver_career_races: int | None = None
    driver_career_wins: int | None = None
    driver_career_podiums: int | None = None
    driver_career_points: float | None = None
    driver_avg_finish_last_3: float | None = None
    driver_avg_finish_last_5: float | None = None
    driver_avg_quali_last_3: float | None = None
    driver_avg_quali_last_5: float | None = None
    driver_dnf_rate_last_10: float | None = None
    driver_podium_rate_last_10: float | None = None
    driver_position_gain_last_5: float | None = None
    driver_recent_form_ewma: float | None = None
    driver_championship_position_current: int | None = None
    driver_points_current: float | None = None

    # --- Features statiques constructeur (FE-002) ---
    constructor_career_wins: int | None = None
    constructor_career_podiums: int | None = None
    constructor_avg_finish_last_3: float | None = None
    constructor_avg_finish_last_5: float | None = None
    constructor_avg_quali_last_5: float | None = None
    constructor_dnf_rate_last_10: float | None = None
    constructor_championship_position_current: int | None = None
    constructor_points_current: float | None = None

    # --- Features circuit (FE-003) ---
    driver_circuit_avg_finish: float | None = None
    driver_circuit_races: int | None = None
    driver_circuit_podiums: int | None = None
    constructor_circuit_avg_finish: float | None = None
    constructor_circuit_races: int | None = None

    # --- Features week-end (FE-005) — null + flag available ---
    fp1_best_lap: float | None = None
    fp1_available: bool = False
    fp2_best_lap: float | None = None
    fp2_available: bool = False
    fp3_best_lap: float | None = None
    fp3_available: bool = False
    quali_position: int | None = None
    quali_available: bool = False
    quali_gap_to_pole: float | None = None
    sprint_position: int | None = None
    sprint_available: bool = False
    sprint_grid_position: int | None = None
    sprint_points: float | None = None
    sprint_fastest_lap: bool | None = None
    grid_position: int | None = None
    grid_available: bool = False

    # --- Météo (FE-006, P1) ---
    forecast_air_temp: float | None = None
    forecast_track_temp: float | None = None
    forecast_humidity: float | None = None
    forecast_rain_prob: float | None = None
    forecast_wind_speed: float | None = None
    weather_available: bool = False

    # --- Traçabilité (DATA-008) ---
    data_retrieved_at: datetime
    fastf1_sessions_used: list[str] = Field(default_factory=list)
    openf1_sessions_used: list[str] = Field(default_factory=list)
    weather_source: Literal["open-meteo", "fastf1", "openf1", "none"] = "none"

    # --- Disponibilité temporelle des features (DS-004) ---
    driver_features_available_at: datetime | None = None
    constructor_features_available_at: datetime | None = None
    circuit_features_available_at: datetime | None = None
    weekend_features_available_at: dict[str, datetime] = Field(default_factory=dict)
    weather_features_available_at: datetime | None = None
    recent_form_available_at: datetime | None = None
    target_available_at: datetime | None = None

    # --- Validateurs ---
    @field_validator("driver_code", mode="before")
    @classmethod
    def _upper_driver_code(cls, v: str) -> str:
        return v.strip().upper()

    @field_validator(
        "race_start_utc",
        "race_end_utc",
        "prediction_timestamp",
        "data_retrieved_at",
        "driver_features_available_at",
        "constructor_features_available_at",
        "circuit_features_available_at",
        "weather_features_available_at",
        "recent_form_available_at",
        "target_available_at",
        mode="before",
    )
    @classmethod
    def _ensure_utc(cls, v: datetime | None) -> datetime | None:
        if v is None:
            return None
        if v.tzinfo is None:
            raise ValueError("datetime must be timezone-aware (UTC)")
        return v.astimezone(UTC)

    @field_validator("session_state", mode="before")
    @classmethod
    def _validate_session_state(cls, v: str) -> str:
        valid = [
            "PRE_WEEKEND",
            "PRACTICE",
            "FP1",
            "FP2",
            "FP3",
            "SPRINT_QUALIFYING",
            "SPRINT",
            "QUALIFYING",
            "PRE_RACE",
            "POST_RACE",
        ]
        if v not in valid:
            raise ValueError(f"Invalid session_state: {v}. Must be one of {valid}")
        return v

    @field_validator("weekend_features_available_at", mode="before")
    @classmethod
    def _ensure_weekend_timestamps_utc(cls, v: object) -> dict[str, datetime | None]:
        if not isinstance(v, dict):
            return v  # type: ignore[return-value]
        result: dict[str, datetime | None] = {}
        for k, dt in v.items():
            if dt is not None:
                if dt.tzinfo is None:
                    msg = "weekend_features_available_at values must be timezone-aware (UTC)"
                    raise ValueError(msg)
                result[k] = dt.astimezone(UTC)
            else:
                result[k] = None
        return result

    @model_validator(mode="after")
    def _check_target_coherence(self) -> MainDatasetRow:
        if self.finishing_position is not None:
            if self.dnf is True:
                raise ValueError("finishing_position set but dnf=True")
            if self.dns is True or self.dsq is True:
                raise ValueError("finishing_position set but dns/dsq=True")
            if self.finishing_position <= 3 and self.podium is not True:
                raise ValueError("Top 3 finish requires podium=True")
            if self.finishing_position == 1 and self.winner is not True:
                raise ValueError("P1 finish requires winner=True")
        return self

    @property
    def pk(self) -> tuple[int, int, str]:
        return (self.season, self.round, self.driver_code)


MAIN_DATASET_ARROW_SCHEMA = pa.schema(
    [
        # PK
        pa.field("season", pa.int16(), nullable=False),
        pa.field("round", pa.int8(), nullable=False),
        pa.field("driver_code", pa.string(), nullable=False),
        # IDs
        pa.field("driver_number", pa.int8(), nullable=True),
        pa.field("dataset_version", pa.string(), nullable=False),
        pa.field("feature_version", pa.string(), nullable=False),
        # Contexte
        pa.field("grand_prix", pa.string(), nullable=False),
        pa.field("country", pa.string(), nullable=False),
        pa.field("circuit", pa.string(), nullable=False),
        pa.field("has_sprint", pa.bool_(), nullable=False),
        pa.field("event_format", pa.string(), nullable=False),
        pa.field("race_start_utc", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("race_end_utc", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("prediction_timestamp", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("session_state", pa.string(), nullable=False),
        # Target
        pa.field("finishing_position", pa.int8(), nullable=True),
        pa.field("dnf", pa.bool_(), nullable=True),
        pa.field("dns", pa.bool_(), nullable=True),
        pa.field("dsq", pa.bool_(), nullable=True),
        pa.field("podium", pa.bool_(), nullable=True),
        pa.field("top5", pa.bool_(), nullable=True),
        pa.field("winner", pa.bool_(), nullable=True),
        # Driver features
        pa.field("driver_career_races", pa.int32(), nullable=True),
        pa.field("driver_career_wins", pa.int32(), nullable=True),
        pa.field("driver_career_podiums", pa.int32(), nullable=True),
        pa.field("driver_career_points", pa.float64(), nullable=True),
        pa.field("driver_avg_finish_last_3", pa.float64(), nullable=True),
        pa.field("driver_avg_finish_last_5", pa.float64(), nullable=True),
        pa.field("driver_avg_quali_last_3", pa.float64(), nullable=True),
        pa.field("driver_avg_quali_last_5", pa.float64(), nullable=True),
        pa.field("driver_dnf_rate_last_10", pa.float64(), nullable=True),
        pa.field("driver_podium_rate_last_10", pa.float64(), nullable=True),
        pa.field("driver_position_gain_last_5", pa.float64(), nullable=True),
        pa.field("driver_recent_form_ewma", pa.float64(), nullable=True),
        pa.field("driver_championship_position_current", pa.int8(), nullable=True),
        pa.field("driver_points_current", pa.float64(), nullable=True),
        # Constructor features
        pa.field("constructor_career_wins", pa.int32(), nullable=True),
        pa.field("constructor_career_podiums", pa.int32(), nullable=True),
        pa.field("constructor_avg_finish_last_3", pa.float64(), nullable=True),
        pa.field("constructor_avg_finish_last_5", pa.float64(), nullable=True),
        pa.field("constructor_avg_quali_last_5", pa.float64(), nullable=True),
        pa.field("constructor_dnf_rate_last_10", pa.float64(), nullable=True),
        pa.field("constructor_championship_position_current", pa.int8(), nullable=True),
        pa.field("constructor_points_current", pa.float64(), nullable=True),
        # Circuit features
        pa.field("driver_circuit_avg_finish", pa.float64(), nullable=True),
        pa.field("driver_circuit_races", pa.int32(), nullable=True),
        pa.field("driver_circuit_podiums", pa.int32(), nullable=True),
        pa.field("constructor_circuit_avg_finish", pa.float64(), nullable=True),
        pa.field("constructor_circuit_races", pa.int32(), nullable=True),
        # Weekend features
        pa.field("fp1_best_lap", pa.float64(), nullable=True),
        pa.field("fp1_available", pa.bool_(), nullable=False),
        pa.field("fp2_best_lap", pa.float64(), nullable=True),
        pa.field("fp2_available", pa.bool_(), nullable=False),
        pa.field("fp3_best_lap", pa.float64(), nullable=True),
        pa.field("fp3_available", pa.bool_(), nullable=False),
        pa.field("quali_position", pa.int8(), nullable=True),
        pa.field("quali_available", pa.bool_(), nullable=False),
        pa.field("quali_gap_to_pole", pa.float64(), nullable=True),
        pa.field("sprint_position", pa.int8(), nullable=True),
        pa.field("sprint_available", pa.bool_(), nullable=False),
        pa.field("sprint_grid_position", pa.int8(), nullable=True),
        pa.field("sprint_points", pa.float64(), nullable=True),
        pa.field("sprint_fastest_lap", pa.bool_(), nullable=True),
        pa.field("grid_position", pa.int8(), nullable=True),
        pa.field("grid_available", pa.bool_(), nullable=False),
        # Weather
        pa.field("forecast_air_temp", pa.float64(), nullable=True),
        pa.field("forecast_track_temp", pa.float64(), nullable=True),
        pa.field("forecast_humidity", pa.float64(), nullable=True),
        pa.field("forecast_rain_prob", pa.float64(), nullable=True),
        pa.field("forecast_wind_speed", pa.float64(), nullable=True),
        pa.field("weather_available", pa.bool_(), nullable=False),
        # Provenance
        pa.field("data_retrieved_at", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("fastf1_sessions_used", pa.list_(pa.string()), nullable=False),
        pa.field("openf1_sessions_used", pa.list_(pa.string()), nullable=False),
        pa.field("weather_source", pa.string(), nullable=False),
        # Disponibilité temporelle (DS-004)
        pa.field("driver_features_available_at", pa.timestamp("us", tz="UTC"), nullable=True),
        pa.field("constructor_features_available_at", pa.timestamp("us", tz="UTC"), nullable=True),
        pa.field("circuit_features_available_at", pa.timestamp("us", tz="UTC"), nullable=True),
        pa.field(
            "weekend_features_available_at",
            pa.map_(pa.string(), pa.timestamp("us", tz="UTC")),
            nullable=False,
        ),
        pa.field("weather_features_available_at", pa.timestamp("us", tz="UTC"), nullable=True),
        pa.field("recent_form_available_at", pa.timestamp("us", tz="UTC"), nullable=True),
        pa.field("target_available_at", pa.timestamp("us", tz="UTC"), nullable=True),
    ],
    metadata={
        b"dataset_version": DATASET_VERSION.encode(),
        b"feature_version": FEATURE_VERSION.encode(),
    },
)

DATASET_COLUMNS_BY_VERSION: dict[str, list[str]] = {
    "dataset_v1": [f.name for f in MAIN_DATASET_ARROW_SCHEMA],
}


def row_to_arrow_dict(row: MainDatasetRow) -> dict:
    d = row.model_dump()
    # S'assurer que les listes sont des list Python (pas tuple)
    for k, v in d.items():
        if isinstance(v, tuple):
            d[k] = list(v)
    # Convertir dict weekend_features_available_at en liste de tuples pour PyArrow map
    wfa = "weekend_features_available_at"
    if wfa in d and isinstance(d[wfa], dict):
        d[wfa] = list(d[wfa].items())
    return d
