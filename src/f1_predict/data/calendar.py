from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator
from structlog.stdlib import BoundLogger

from f1_predict.config.logging import get_logger
from f1_predict.config.settings import DataSettings, get_settings

if TYPE_CHECKING:
    from f1_predict.data.fastf1_client import FastF1Client

__all__ = [
    "CalendarError",
    "SeasonNotFoundError",
    "RaceNotFoundError",
    "CalendarUnavailableError",
    "CalendarEvent",
    "CalendarProvider",
    "InMemoryCalendarProvider",
    "StaticCalendarProvider",
    "CachedCalendarProvider",
    "FastF1CalendarProvider",
    "RaceCalendar",
]


class CalendarError(Exception):
    """Erreur générique liée au calendrier des courses."""


class SeasonNotFoundError(CalendarError):
    """Erreur levée lorsqu'une saison n'est pas trouvée dans le calendrier."""


class RaceNotFoundError(CalendarError):
    """Erreur levée lorsqu'un Grand Prix n'est pas trouvé dans le calendrier."""


class CalendarUnavailableError(CalendarError):
    """Erreur levée lorsque le calendrier n'est pas disponible (ex: FastF1 non installé)."""


class CalendarEvent(BaseModel, frozen=True, extra="forbid"):
    """Une ligne du calendrier: 1 GP"""

    season: int = Field(ge=1950, le=2100, description="Année de la saison")
    round: int = Field(ge=1, le=30, description="Numéro du Grand Prix dans la saison")
    grand_prix: str = Field(min_length=1, description="Nom du Grand Prix")
    country: str = Field(min_length=1, description="Pays du Grand Prix")
    circuit: str = Field(min_length=1, description="Nom du circuit")
    start: datetime = Field(description="Début du week-end de course (UTC)")
    end: datetime = Field(description="Fin du week-end de course (UTC)")
    has_sprint: bool = Field(default=False, description="Week-end avec course sprint")
    event_format: str = Field(default="conventional", description="Format brut source")

    @field_validator("grand_prix", "country", "circuit", "event_format", mode="before")
    @classmethod
    def _strip_non_empty(cls, v: Any) -> Any:
        if isinstance(v, str):
            stripped = v.strip()
            if not stripped:
                raise ValueError("must be non-empty")
            return stripped
        return v

    @field_validator("start", "end")
    @classmethod
    def _ensure_aware(cls, v: datetime) -> datetime:
        if isinstance(v, datetime) and v.tzinfo is None:
            raise ValueError("must be timezone-aware")
        return v

    @model_validator(mode="after")
    def _check_coherence(self) -> CalendarEvent:
        if self.start >= self.end:
            raise ValueError("start must be before end")
        return self

    @property
    def race_id(self) -> str:
        """Même format que RaceContext.race_id, ex. ``2026-18``."""
        return f"{self.season}-{self.round:02d}"

    @property
    def event_key(self) -> str:
        """Même format que RaceContext.event_key, ex. ``2026-singapore-grand-prix``."""
        slug = self.grand_prix.strip().lower().replace(" ", "-")
        slug = re.sub(r"[^a-z0-9-]", "", slug)
        slug = re.sub(r"-+", "-", slug).strip("-")
        return f"{self.season}-{slug}"

    @property
    def duration_days(self) -> int:
        return (self.end.date() - self.start.date()).days + 1

    def to_log_dict(self) -> dict[str, Any]:
        return {
            "season": self.season,
            "round": self.round,
            "race_id": self.race_id,
            "event_key": self.event_key,
            "grand_prix": self.grand_prix,
            "has_sprint": self.has_sprint,
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
        }


class CalendarProvider(Protocol):
    def fetch_season(self, season: int) -> tuple[CalendarEvent, ...]:
        """Retourne les events bruts d'une saison (non triés acceptés)."""
        ...


def _slugify(value: str) -> str:
    slug = value.strip().lower().replace(" ", "-").replace("_", "-")
    slug = re.sub(r"[^a-z0-9-]", "", slug)
    return re.sub(r"-+", "-", slug).strip("-")


class InMemoryCalendarProvider:
    def __init__(self, events: tuple[CalendarEvent, ...] | list[CalendarEvent]) -> None:
        self._events = tuple(events)

    def fetch_season(self, season: int) -> tuple[CalendarEvent, ...]:
        return tuple(e for e in self._events if e.season == season)


class StaticCalendarProvider:
    def __init__(self, base_dir: Path, *, logger: BoundLogger | None = None) -> None:
        self._base = base_dir
        self._logger = logger if logger is not None else get_logger(__name__)

    def _path_for(self, season: int) -> Path:
        return self._base / str(season) / "calendar.json"

    def fetch_season(self, season: int) -> tuple[CalendarEvent, ...]:
        path = self._path_for(season)
        self._logger.info("calendar.static.read", season=season, path=str(path))
        if not path.exists():
            raise SeasonNotFoundError(f"Calendar file not found for season {season}: {path}")
        try:
            raw: Any = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise CalendarUnavailableError(f"Invalid JSON: {path}: {e}") from e
        if not isinstance(raw, list) or not raw:
            raise SeasonNotFoundError(f"Empty static calendar: {path}")
        try:
            return tuple(CalendarEvent.model_validate(item) for item in raw)
        except ValidationError as e:
            raise CalendarUnavailableError(f"Invalid events in {path}: {e}") from e


class CachedCalendarProvider:
    def __init__(
        self,
        inner: CalendarProvider,
        cache_dir: Path,
        ttl_hours: float = 24.0,
        *,
        logger: BoundLogger | None = None,
    ) -> None:
        self._inner = inner
        self._cache_dir = cache_dir
        self._ttl = timedelta(hours=ttl_hours)
        self._logger = logger if logger is not None else get_logger(__name__)

    def _cache_path(self, season: int) -> Path:
        return self._cache_dir / f"calendar-{season}.json"

    def fetch_season(self, season: int) -> tuple[CalendarEvent, ...]:
        path = self._cache_path(season)
        now = datetime.now(UTC)
        if path.exists():
            age = now - datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
            if age <= self._ttl:
                try:
                    raw: Any = json.loads(path.read_text(encoding="utf-8"))
                    events = tuple(CalendarEvent.model_validate(item) for item in raw)
                    self._logger.info("calendar.cache.hit", season=season, path=str(path))
                    return events
                except (json.JSONDecodeError, ValidationError, ValueError) as e:
                    self._logger.warning("calendar.cache.corrupt", season=season, error=str(e))
        self._logger.info("calendar.cache.miss", season=season, path=str(path))
        events = self._inner.fetch_season(season)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps([e.model_dump(mode="json") for e in events], indent=2),
            encoding="utf-8",
        )
        tmp.replace(path)
        return events


class FastF1CalendarProvider:
    """Provider calendrier utilisant FastF1Client"""

    def __init__(
        self,
        client: FastF1Client | None = None,
        *,
        cache_dir: Path | None = None,
        cache_enabled: bool = True,
        telemetry_downsample_hz: float = 1.0,
        logger: BoundLogger | None = None,
    ) -> None:
        if client is not None:
            self._client: FastF1Client = client
        else:
            from f1_predict.data.fastf1_client import FastF1Client as _FastF1Client

            settings = get_settings()
            effective_cache = cache_dir or Path(settings.data.cache_dir)
            self._client = _FastF1Client(
                cache_dir=effective_cache,
                cache_enabled=cache_enabled,
                telemetry_downsample_hz=telemetry_downsample_hz,
                logger=logger,
            )

    def fetch_season(self, season: int) -> tuple[CalendarEvent, ...]:
        return self._client.fetch_season_calendar(season)


class RaceCalendar:
    def __init__(
        self,
        provider: CalendarProvider,
        *,
        data_settings: DataSettings | None = None,
        logger: BoundLogger | None = None,
    ) -> None:
        self._provider = provider
        self._settings = data_settings if data_settings is not None else get_settings().data
        self._logger = logger if logger is not None else get_logger(__name__)

    def _resolve_season(self, season: int | None) -> int:
        eff = self._settings.season if season is None else season
        if not 1950 <= eff <= 2100:
            raise ValueError(f"Invalid season: {eff}. Must be between 1950 and 2100.")
        return eff

    def get_season_calendar(self, season: int | None = None) -> tuple[CalendarEvent, ...]:
        eff = self._resolve_season(season)
        self._logger.info(
            "calendar.get_season_calendar.start",
            season=eff,
            provider=type(self._provider).__name__,
        )
        events = self._provider.fetch_season(eff)
        if not events:
            raise SeasonNotFoundError(f"No events found for season {eff}.")
        for e in events:
            if e.season != eff:
                raise CalendarError(f"Mixed seasons: expected {eff}, got {e.season}")
        seen: set[int] = set()
        for e in events:
            if e.round in seen:
                raise CalendarError(f"Duplicate round {e.round} in season {eff}")
            seen.add(e.round)
        ordered = tuple(sorted(events, key=lambda e: e.round))
        self._logger.info(
            "calendar.get_season_calendar.done",
            season=eff,
            n_events=len(ordered),
        )
        return ordered

    def get_race(self, season: int, round: int | str) -> CalendarEvent:
        events = self.get_season_calendar(season)
        if isinstance(round, int):
            for e in events:
                if e.round == round:
                    self._logger.info("calendar.get_race.done", **e.to_log_dict())
                    return e
            raise RaceNotFoundError(f"Round {round} not found in season {season}.")
        text = round.strip()
        if not text:
            raise RaceNotFoundError("Empty race identifier")
        if text.isdigit():
            wanted = int(text)
            for e in events:
                if e.round == wanted:
                    self._logger.info("calendar.get_race.done", **e.to_log_dict())
                    return e
            raise RaceNotFoundError(f"Round {wanted} not found in season {season}.")
        wanted_slug = _slugify(text)
        candidates = [
            e
            for e in events
            if wanted_slug == _slugify(e.event_key.split("-", 1)[1])
            or wanted_slug in _slugify(e.event_key.split("-", 1)[1])
            or wanted_slug in _slugify(e.grand_prix)
        ]
        if len(candidates) == 1:
            self._logger.info("calendar.get_race.done", **candidates[0].to_log_dict())
            return candidates[0]
        keys = [e.event_key for e in candidates]
        raise RaceNotFoundError(f"No race={round!r} in season {season}. Got {keys}")

    def get_next_race(
        self, season: int | None = None, *, now: datetime | None = None
    ) -> CalendarEvent | None:
        eff_now = now if now is not None else datetime.now(UTC)
        if eff_now.tzinfo is None:
            raise ValueError("must be timezone-aware")
        events = self.get_season_calendar(season)
        for e in events:
            if e.end >= eff_now:
                self._logger.info("calendar.get_next_race.done", **e.to_log_dict())
                return e
        self._logger.info("calendar.get_next_race.empty", season=self._resolve_season(season))
        return None
