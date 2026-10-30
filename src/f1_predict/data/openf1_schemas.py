"""DATA-004 — Contrats OpenF1 : helpers de parsing, exceptions, modèles et envelope.

Ce module définit tout ce que le reste du projet a le droit de connaître du
sous-système OpenF1 :
- le statut de disponibilité d'une donnée (``DataAvailability``) ;
- les modèles pydantic par endpoint (champs documentés par openf1.org) ;
- l'enveloppe générique ``OpenF1Data`` retournée par toutes les méthodes du
  client, qui distingue explicitement disponible / vide / partiel / non
  publié / auth requis / indisponible, sans jamais normaliser en silence.

Délibérément des champs optionnels ``None`` quand l'API les omet (données
partielles) : les valeurs manquantes ne sont jamais remplacées par zéro.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Generic, TypeVar, Union

from pydantic import BaseModel, ConfigDict, field_validator

__all__ = [
    "DataAvailability",
    "DurationLike",
    "OpenF1AuthError",
    "OpenF1Data",
    "OpenF1DataError",
    "OpenF1Driver",
    "OpenF1Error",
    "OpenF1Interval",
    "OpenF1Lap",
    "OpenF1Meeting",
    "OpenF1Pit",
    "OpenF1Position",
    "OpenF1QueryError",
    "OpenF1RaceControl",
    "OpenF1Session",
    "OpenF1SessionResult",
    "OpenF1StartingGrid",
    "OpenF1Stint",
    "OpenF1StoreError",
    "OpenF1UnavailableError",
    "OpenF1Weather",
    "ensure_aware_datetime",
    "parse_duration_like",
]


# ---------------------------------------------------------------------------
# Exceptions (contrats d'erreurs du sous-système OpenF1)
# ---------------------------------------------------------------------------
class OpenF1Error(Exception):
    """Erreur générique liée au sous-système OpenF1."""


class OpenF1UnavailableError(OpenF1Error):
    """API injoignable : timeout, erreur réseau, 429/5xx après épuisement."""


class OpenF1AuthError(OpenF1Error):
    """Accès refusé : ressource réservée à l'abonnement live (401/403)."""


class OpenF1QueryError(OpenF1Error):
    """Requête mal formée ou ressource absente (400/404). Pas de retry."""


class OpenF1DataError(OpenF1Error):
    """Réponse HTTP 200 inexploitable (JSON invalide, volume non borné...)."""


class OpenF1StoreError(OpenF1Error):
    """Échec de sérialisation/cohérence du stockage brut minimal."""


# ---------------------------------------------------------------------------
# Helpers de parsing (partagés, purs et testables isolément)
# ---------------------------------------------------------------------------
def ensure_aware_datetime(value: Any) -> Any:
    """Normalise un datetime naïf en UTC ; laisse pydantic traiter les strings."""
    if isinstance(value, datetime):
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value
    return value


DurationLike = Union[float, str, "list[float]"]


def parse_duration_like(value: Any) -> Any:
    """Normalise duration/gap_to_leader : float | str ('+1 LAP') | list | None.

    L'API retourne un seconds-float pour les courses, une liste de 3 valeurs
    pour les qualifications, la chaîne "+1 LAP" pour un pilote doublé, ou null.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        return [float(v) if isinstance(v, (int, float)) else v for v in value]
    return value


_BOOL_TRUE = {"true", "1", "yes"}


def parse_bool_like(value: Any) -> Any:
    """Normalise rainfall / is_cancelled : int 0/1, str, bool -> bool | None."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in _BOOL_TRUE
    return value


# ---------------------------------------------------------------------------
# Énumération de disponibilité
# ---------------------------------------------------------------------------
class DataAvailability(StrEnum):
    """État de disponibilité d'une donnée récupérée via OpenF1.

    Ces situations ne doivent jamais être confondues par les appels du
    pipeline : une donnée indisponible n'est jamais substituée par zéro.
    """

    AVAILABLE = "AVAILABLE"
    EMPTY = "EMPTY"
    PARTIAL = "PARTIAL"
    NOT_PUBLISHED = "NOT_PUBLISHED"
    AUTH_REQUIRED = "AUTH_REQUIRED"
    UNAVAILABLE = "UNAVAILABLE"

    def __str__(self) -> str:
        return self.value

    @property
    def has_records(self) -> bool:
        return self in (DataAvailability.AVAILABLE, DataAvailability.PARTIAL)


# ---------------------------------------------------------------------------
# Socle commun aux modèles endpoints
# ---------------------------------------------------------------------------
class _OpenF1Base(BaseModel):
    """Socle : frozen, champs extra conservés (aucune perte silencieuse)."""

    model_config = ConfigDict(frozen=True, extra="allow")

    def missing_fields(self) -> tuple[str, ...]:
        """Champs déclarés (document OpenF1) absents de la réponse reçue.

        Sert à traiter explicitement les données partielles (DATA-004-T06) :
        les champs absents restent ``None``, jamais remplacés par zéro.
        """
        declared = set(type(self).model_fields)
        provided = set(self.model_fields_set)
        return tuple(sorted(declared - provided))

    def extra_fields(self) -> dict[str, Any]:
        """Champs renvoyés par l'API mais absents du modèle (environnement)."""
        extra = self.model_extra
        return dict(extra) if extra else {}


# ---------------------------------------------------------------------------
# Modèles par endpoint
# ---------------------------------------------------------------------------
class OpenF1Meeting(_OpenF1Base):
    """Un Grand Prix / week-end (endpoint ``meetings``)."""

    meeting_key: int
    year: int
    date_start: datetime
    date_end: datetime | None = None
    meeting_name: str | None = None
    meeting_official_name: str | None = None
    circuit_short_name: str | None = None
    circuit_key: int | None = None
    circuit_type: str | None = None
    country_name: str | None = None
    country_code: str | None = None
    country_key: int | None = None
    location: str | None = None
    gmt_offset: str | None = None
    is_cancelled: bool | None = None

    @field_validator("date_start", "date_end", mode="before")
    @classmethod
    def _ensure_aware(cls, v: Any) -> Any:
        return ensure_aware_datetime(v)

    @field_validator("is_cancelled", mode="before")
    @classmethod
    def _bool_or_none(cls, v: Any) -> Any:
        return parse_bool_like(v)


class OpenF1Session(_OpenF1Base):
    """Une session (endpoint ``sessions``)."""

    session_key: int
    meeting_key: int
    session_name: str
    year: int
    date_start: datetime
    session_type: str | None = None
    date_end: datetime | None = None
    circuit_short_name: str | None = None
    circuit_key: int | None = None
    country_name: str | None = None
    country_code: str | None = None
    country_key: int | None = None
    location: str | None = None
    gmt_offset: str | None = None
    is_cancelled: bool | None = None

    @field_validator("date_start", "date_end", mode="before")
    @classmethod
    def _ensure_aware(cls, v: Any) -> Any:
        return ensure_aware_datetime(v)

    @field_validator("is_cancelled", mode="before")
    @classmethod
    def _bool_or_none(cls, v: Any) -> Any:
        return parse_bool_like(v)


class OpenF1Driver(_OpenF1Base):
    """Un pilote engagé dans une session (endpoint ``drivers``)."""

    driver_number: int
    session_key: int | None = None
    meeting_key: int | None = None
    broadcast_name: str | None = None
    full_name: str | None = None
    first_name: str | None = None
    last_name: str | None = None
    name_acronym: str | None = None
    team_name: str | None = None
    team_colour: str | None = None
    headshot_url: str | None = None
    country_code: str | None = None


class OpenF1Lap(_OpenF1Base):
    """Un tour chronométré (endpoint ``laps``)."""

    driver_number: int
    lap_number: int
    session_key: int | None = None
    meeting_key: int | None = None
    lap_duration: float | None = None
    duration_sector_1: float | None = None
    duration_sector_2: float | None = None
    duration_sector_3: float | None = None
    i1_speed: float | None = None
    i2_speed: float | None = None
    st_speed: float | None = None
    is_pit_out_lap: bool | None = None
    date_start: datetime | None = None
    segments_sector_1: tuple[int, ...] | None = None
    segments_sector_2: tuple[int, ...] | None = None
    segments_sector_3: tuple[int, ...] | None = None

    @field_validator("date_start", mode="before")
    @classmethod
    def _ensure_aware(cls, v: Any) -> Any:
        return ensure_aware_datetime(v)


class OpenF1Position(_OpenF1Base):
    """Une observation de position (endpoint ``position``)."""

    driver_number: int
    position: int
    date: datetime
    session_key: int | None = None
    meeting_key: int | None = None

    @field_validator("date", mode="before")
    @classmethod
    def _ensure_aware(cls, v: Any) -> Any:
        return ensure_aware_datetime(v)


class OpenF1Interval(_OpenF1Base):
    """Un relevé d'écart (endpoint ``intervals``, courses uniquement)."""

    driver_number: int
    date: datetime
    interval: DurationLike | None = None
    gap_to_leader: DurationLike | None = None
    session_key: int | None = None
    meeting_key: int | None = None

    @field_validator("date", mode="before")
    @classmethod
    def _ensure_aware(cls, v: Any) -> Any:
        return ensure_aware_datetime(v)

    @field_validator("interval", "gap_to_leader", mode="before")
    @classmethod
    def _duration_like(cls, v: Any) -> Any:
        return parse_duration_like(v)


class OpenF1Stint(_OpenF1Base):
    """Un relais pneumatique (endpoint ``stints``)."""

    driver_number: int
    stint_number: int
    session_key: int | None = None
    meeting_key: int | None = None
    compound: str | None = None
    lap_start: int | None = None
    lap_end: int | None = None
    tyre_age_at_start: int | None = None


class OpenF1Pit(_OpenF1Base):
    """Un passage par la voie des stands (endpoint ``pit``)."""

    driver_number: int
    date: datetime
    session_key: int | None = None
    meeting_key: int | None = None
    lap_number: int | None = None
    lane_duration: float | None = None
    pit_duration: float | None = None
    stop_duration: float | None = None

    @field_validator("date", mode="before")
    @classmethod
    def _ensure_aware(cls, v: Any) -> Any:
        return ensure_aware_datetime(v)


class OpenF1Weather(_OpenF1Base):
    """Un relevé météo piste (endpoint ``weather``)."""

    date: datetime
    session_key: int | None = None
    meeting_key: int | None = None
    air_temperature: float | None = None
    track_temperature: float | None = None
    humidity: float | None = None
    pressure: float | None = None
    rainfall: bool | None = None
    wind_direction: int | None = None
    wind_speed: float | None = None

    @field_validator("date", mode="before")
    @classmethod
    def _ensure_aware(cls, v: Any) -> Any:
        return ensure_aware_datetime(v)

    @field_validator("rainfall", mode="before")
    @classmethod
    def _bool_or_none(cls, v: Any) -> Any:
        return parse_bool_like(v)


class OpenF1RaceControl(_OpenF1Base):
    """Un message de direction de course (endpoint ``race_control``)."""

    category: str
    date: datetime
    message: str
    session_key: int | None = None
    meeting_key: int | None = None
    driver_number: int | None = None
    flag: str | None = None
    lap_number: int | None = None
    qualifying_phase: int | None = None
    scope: str | None = None
    sector: int | None = None

    @field_validator("date", mode="before")
    @classmethod
    def _ensure_aware(cls, v: Any) -> Any:
        return ensure_aware_datetime(v)


class OpenF1SessionResult(_OpenF1Base):
    """Une ligne de résultat publié (endpoint ``session_result``).

    ``duration`` / ``gap_to_leader`` : float pour une course, liste de 3
    valeurs (Q1/Q2/Q3) en qualification, "+1 LAP" si doublé, null si DNF.
    """

    driver_number: int
    position: int
    session_key: int | None = None
    meeting_key: int | None = None
    duration: DurationLike | None = None
    gap_to_leader: DurationLike | None = None
    number_of_laps: int | None = None
    dnf: bool | None = None
    dns: bool | None = None
    dsq: bool | None = None

    @field_validator("duration", "gap_to_leader", mode="before")
    @classmethod
    def _duration_like(cls, v: Any) -> Any:
        return parse_duration_like(v)


class OpenF1StartingGrid(_OpenF1Base):
    """Une ligne de grille de départ (endpoint ``starting_grid``)."""

    driver_number: int
    position: int
    session_key: int | None = None
    meeting_key: int | None = None
    lap_duration: float | None = None


# ---------------------------------------------------------------------------
# Enveloppe générique retournée par le client
# ---------------------------------------------------------------------------
TModel = TypeVar("TModel", bound=_OpenF1Base)


class OpenF1Data(BaseModel, Generic[TModel], frozen=True):
    """Résultat homogène de tout ``get_*`` du client OpenF1.

    ``endpoint`` / ``params`` / ``retrieved_at`` : traçabilité de la source.
    ``availability`` : statut explicite (jamais vide = mal formulé).
    ``unknown_fields`` / ``skipped_rows`` : la normalisation ne perd jamais
    silencieusement d'information.
    """

    endpoint: str
    params: dict[str, str]
    retrieved_at: datetime
    availability: DataAvailability
    records: tuple[TModel, ...] = ()
    unknown_fields: tuple[str, ...] = ()
    skipped_rows: int = 0
    driver_coverage: float | None = None
    cached: bool = False
    error: str | None = None

    @field_validator("retrieved_at", mode="before")
    @classmethod
    def _ensure_aware(cls, v: Any) -> Any:
        return ensure_aware_datetime(v)

    @property
    def n_records(self) -> int:
        return len(self.records)

    def to_log_dict(self) -> dict[str, Any]:
        """Résumé journalisable : source, session, résultat de l'opération."""
        return {
            "endpoint": self.endpoint,
            "params": dict(self.params),
            "retrieved_at": self.retrieved_at.isoformat(),
            "availability": str(self.availability),
            "n_records": self.n_records,
            "skipped_rows": self.skipped_rows,
            "unknown_fields": list(self.unknown_fields),
            "driver_coverage": self.driver_coverage,
            "cached": self.cached,
            "error": self.error,
        }
