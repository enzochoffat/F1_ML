from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import fastf1
import pandas as pd
from pydantic import BaseModel, Field, field_validator
from structlog.stdlib import BoundLogger

from f1_predict.config.logging import get_logger
from f1_predict.data.calendar import CalendarEvent, RaceCalendar
from f1_predict.data.openf1_schemas import DataAvailability
from f1_predict.data.repository import RawDataRepository
from f1_predict.domain.race import RaceContext

__all__ = [
    "CacheError",
    "DataValidationError",
    "FastF1Client",
    "FastF1DriverInfo",
    "FastF1Error",
    "FastF1Lap",
    "FastF1SessionInfo",
    "FastF1SessionResult",
    "FastF1Telemetry",
    "FastF1Weather",
    "SESSION_ALIASES",
    "SessionNotAvailableError",
    "_normalize_session_name",
]


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class FastF1Error(Exception):
    """Erreur générique liée au client FastF1."""


class SessionNotAvailableError(FastF1Error):
    """Session non disponible (future, annulée, données absentes...)."""


class CacheError(FastF1Error):
    """Erreur liée au cache FastF1."""


class DataValidationError(FastF1Error):
    """Erreur de validation des données FastF1."""


# ---------------------------------------------------------------------------
# Alias sessions -> noms canoniques FastF1
# ---------------------------------------------------------------------------
SESSION_ALIASES: dict[str, str] = {
    "FP1": "Practice 1",
    "PRACTICE_1": "Practice 1",
    "FP2": "Practice 2",
    "PRACTICE_2": "Practice 2",
    "FP3": "Practice 3",
    "PRACTICE_3": "Practice 3",
    "Q": "Qualifying",
    "QUALI": "Qualifying",
    "QUALIFYING": "Qualifying",
    "R": "Race",
    "RACE": "Race",
    "SQ": "Sprint Qualifying",
    "SPRINT_QUALI": "Sprint Qualifying",
    "SPRINT_QUALIFYING": "Sprint Qualifying",
    "SS": "Sprint Shootout",
    "SPRINT_SHOOTOUT": "Sprint Shootout",
    "S": "Sprint",
    "SPRINT": "Sprint",
}


def _normalize_session_name(name: str) -> str:
    key = name.strip().upper().replace(" ", "_").replace("-", "_")
    return SESSION_ALIASES.get(key, name.strip())


# Sessions candidates pour get_available_session (noms canoniques FastF1)
_SESSION_CANDIDATES: tuple[str, ...] = (
    "Practice 1",
    "Practice 2",
    "Practice 3",
    "Sprint Qualifying",
    "Sprint Shootout",
    "Sprint",
    "Qualifying",
    "Race",
)

_TELEMETRY_COLUMNS: tuple[str, ...] = (
    "Time",
    "Date",
    "LapNumber",
    "X",
    "Y",
    "Z",
    "Speed",
    "Throttle",
    "Brake",
    "nGear",
    "RPM",
    "DRS",
)

_EPOCH_START: datetime = datetime(1970, 1, 1, tzinfo=UTC)


def _tz_aware(value: datetime) -> datetime:
    """Attache UTC si le datetime est naïf, convertit vers UTC sinon."""
    return value.astimezone(UTC) if value.tzinfo is not None else value.replace(tzinfo=UTC)


def _parse_iso(value: str) -> datetime:
    """Parse une date ISO ; ValueError homogène en cas de format invalide."""
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as e:
        raise ValueError(f"Invalid time value: {value!r}") from e
    return _tz_aware(parsed)


# ---------------------------------------------------------------------------
# Modèles Pydantic (frozen, extra="forbid")
# ---------------------------------------------------------------------------
class FastF1SessionInfo(BaseModel, frozen=True, extra="forbid"):
    """Métadonnées d'une session FastF1."""

    season: int = Field(ge=1950, le=2100)
    round: int = Field(ge=1, le=30)
    session_name: str
    session_type: str
    date_start: datetime
    date_end: datetime | None = None
    gmt_offset: str | None = None
    circuit_short_name: str | None = None
    country: str | None = None
    location: str | None = None

    @field_validator("date_start", "date_end", mode="before")
    @classmethod
    def _ensure_aware(cls, v: Any) -> Any:
        if v is None:
            return None
        if isinstance(v, datetime) and v.tzinfo is None:
            return v.replace(tzinfo=UTC)
        if isinstance(v, str):
            return _parse_iso(v)
        return v


class FastF1Lap(BaseModel, frozen=True, extra="forbid"):
    """Un tour chronométré."""

    driver: str
    lap_number: int
    lap_time: float | None = None
    sector_1_time: float | None = None
    sector_2_time: float | None = None
    sector_3_time: float | None = None
    compound: str | None = None
    tyre_life: int | None = None
    fresh_tyre: bool | None = None
    is_pit_out: bool | None = None
    is_pit_in: bool | None = None
    speed_trap: float | None = None
    speed_fl: float | None = None
    speed_st: float | None = None
    stint: int | None = None
    track_status: str | None = None
    lap_start_time: datetime | None = None
    lap_start_date: datetime | None = None

    @field_validator("lap_start_time", "lap_start_date", mode="before")
    @classmethod
    def _ensure_aware(cls, v: Any) -> Any:
        if v is None:
            return None
        if isinstance(v, datetime) and v.tzinfo is None:
            return v.replace(tzinfo=UTC)
        if isinstance(v, str):
            return _parse_iso(v)
        return v


class FastF1Telemetry(BaseModel, frozen=True, extra="forbid"):
    """Point de télémétrie (potentiellement downsamplé)."""

    driver: str
    lap_number: int
    time: datetime
    x: float | None = None
    y: float | None = None
    z: float | None = None
    speed: float | None = None
    throttle: float | None = None
    brake: float | None = None
    gear: int | None = None
    rpm: float | None = None
    drs: int | None = None

    @field_validator("time", mode="before")
    @classmethod
    def _ensure_aware(cls, v: Any) -> datetime:
        if isinstance(v, datetime):
            return _tz_aware(v)
        if isinstance(v, str):
            return _parse_iso(v)
        if isinstance(v, (int, float)):
            return _EPOCH_START + timedelta(seconds=float(v))
        raise ValueError(f"Invalid time value: {v!r}")


class FastF1Weather(BaseModel, frozen=True, extra="forbid"):
    """Relevé météo."""

    time: datetime
    air_temp: float | None = None  # °C
    track_temp: float | None = None  # °C
    humidity: float | None = None  # %
    wind_speed: float | None = None  # m/s
    wind_direction: float | None = None  # degrés
    pressure: float | None = None  # mbar
    rain: bool = False

    @field_validator("time", mode="before")
    @classmethod
    def _ensure_aware(cls, v: Any) -> datetime:
        if isinstance(v, datetime):
            return _tz_aware(v)
        if isinstance(v, str):
            return _parse_iso(v)
        raise ValueError(f"Invalid time value: {v!r}")


class FastF1DriverInfo(BaseModel, frozen=True, extra="forbid"):
    """Informations pilote."""

    driver_number: int
    broadcast_name: str
    abbreviation: str | None = None
    full_name: str | None = None
    team_name: str | None = None
    team_color: str | None = None
    headshot_url: str | None = None
    country_code: str | None = None


class FastF1SessionResult(BaseModel, frozen=True, extra="forbid"):
    """Résultat complet d'une session."""

    session_info: FastF1SessionInfo
    laps: tuple[FastF1Lap, ...] = ()
    telemetry: tuple[FastF1Telemetry, ...] = ()
    weather: tuple[FastF1Weather, ...] = ()
    drivers: tuple[FastF1DriverInfo, ...] = ()
    results_df: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def race_id(self) -> str:
        return f"{self.session_info.season}-{self.session_info.round:02d}"


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------
class FastF1Client:
    """Abstraction autour de FastF1.

    Aucun autre module du projet ne doit importer ``fastf1`` directement.
    """

    def __init__(
        self,
        cache_dir: Path,
        *,
        cache_enabled: bool = True,
        telemetry_downsample_hz: float = 1.0,
        logger: BoundLogger | None = None,
        # NOUVEAU: raw data repository pour sauvegarde auto
        raw_store: RawDataRepository | None = None,
        calendar: RaceCalendar | None = None,
    ) -> None:
        self._cache_dir = Path(cache_dir)
        self._cache_enabled = cache_enabled
        self._downsample_hz = max(0.1, telemetry_downsample_hz)
        self._logger = logger if logger is not None else get_logger(__name__)
        self._cache_initialized = False
        self._raw_store = raw_store
        self._calendar = calendar

    # ------------------------------------------------------------------
    # Cache
    # ------------------------------------------------------------------
    def _ensure_cache(self) -> None:
        if self._cache_initialized:
            return
        if self._cache_enabled:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            try:
                if hasattr(fastf1.Cache, "configure"):
                    fastf1.Cache.configure(cache_dir=str(self._cache_dir))
                else:
                    fastf1.Cache.enable_cache(str(self._cache_dir))
                self._logger.info("fastf1.cache.enabled", path=str(self._cache_dir))
            except Exception as e:
                self._logger.warning("fastf1.cache.enable_failed", error=str(e))
                raise CacheError(f"Failed to enable FastF1 cache: {e}") from e
        else:
            try:
                fastf1.Cache.set_disabled(True)
                self._logger.info("fastf1.cache.disabled")
            except Exception as e:
                self._logger.warning("fastf1.cache.disable_failed", error=str(e))
        self._cache_initialized = True

    # ------------------------------------------------------------------
    # Chargement session brute
    # ------------------------------------------------------------------
    def _load_session(
        self,
        season: int,
        round: int,
        session_name: str,
        *,
        load_laps: bool = True,
        load_telemetry: bool = True,
        load_weather: bool = True,
    ) -> fastf1.core.Session:
        self._ensure_cache()
        normalized = _normalize_session_name(session_name)
        self._logger.info(
            "fastf1.session.load.start",
            season=season,
            round=round,
            session=normalized,
            load_laps=load_laps,
            load_telemetry=load_telemetry,
            load_weather=load_weather,
        )
        try:
            session = fastf1.get_session(season, round, normalized)
            session.load(
                laps=load_laps,
                telemetry=load_telemetry,
                weather=load_weather,
                messages=False,
            )
        except Exception as e:
            self._logger.error("fastf1.session.load.failed", error=str(e))
            raise SessionNotAvailableError(
                f"Session {season}-{round}-{normalized} not available: {e}"
            ) from e
        self._logger.info(
            "fastf1.session.load.done",
            season=season,
            round=round,
            session=normalized,
        )
        return session

    # ------------------------------------------------------------------
    # Calendrier
    # ------------------------------------------------------------------
    def fetch_season_calendar(self, season: int) -> tuple[CalendarEvent, ...]:
        self._ensure_cache()
        self._logger.info("fastf1.calendar.fetch", season=season)
        try:
            schedule = fastf1.get_event_schedule(season, include_testing=False)
        except Exception as e:
            self._logger.error("fastf1.calendar.failed", season=season, error=str(e))
            raise FastF1Error(f"Failed to fetch calendar for {season}: {e}") from e

        events: list[CalendarEvent] = []
        for _, row in schedule.iterrows():
            try:
                events.append(self._map_event(row, season))
            except Exception as e:
                self._logger.warning(
                    "fastf1.calendar.event_skip",
                    season=season,
                    round=row.get("RoundNumber"),
                    event_name=row.get("EventName"),
                    error=str(e),
                )
                continue

        if not events:
            raise FastF1Error(f"No valid events found for season {season}")

        self._logger.info("fastf1.calendar.done", season=season, n_events=len(events))
        return tuple(sorted(events, key=lambda e: e.round))

    def _map_event(self, row: pd.Series, season: int) -> CalendarEvent:
        round_num = int(row["RoundNumber"])
        event_name = str(row["EventName"]).strip()
        country = str(row["Country"]).strip()
        location = str(row["Location"]).strip()

        start = self._resolve_event_date(row, "Session1")
        end = self._resolve_event_date(row, "Session5")

        event_format = str(row.get("EventFormat", "conventional")).strip()
        has_sprint = event_format.lower() != "conventional"

        return CalendarEvent(
            season=season,
            round=round_num,
            grand_prix=event_name,
            country=country,
            circuit=location,
            start=start,
            end=end,
            has_sprint=has_sprint,
            event_format=event_format,
        )

    @staticmethod
    def _resolve_event_date(row: pd.Series, prefix: str) -> datetime:
        """Date locale tz-aware préférée, sinon UTC naïf attaché à UTC."""
        for suffix in ("Date", "DateUtc"):
            value = row.get(f"{prefix}{suffix}")
            if value is not None and pd.notna(value):
                return FastF1Client._to_utc(value)
        raise ValueError(f"Missing {prefix} date for event")

    @staticmethod
    def _to_utc(value: Any) -> datetime:
        if isinstance(value, pd.Timestamp):
            dt = value.to_pydatetime()
            return _tz_aware(dt)
        if isinstance(value, datetime):
            return _tz_aware(value)
        if isinstance(value, str):
            return _parse_iso(value)
        raise ValueError(f"Cannot convert to datetime: {value!r}")

    # ------------------------------------------------------------------
    # Sessions disponibles
    # ------------------------------------------------------------------
    def get_available_sessions(self, season: int, round: int) -> tuple[str, ...]:
        self._ensure_cache()
        try:
            event = fastf1.get_event(season, round)
        except Exception as e:
            self._logger.error(
                "fastf1.available_sessions.failed",
                season=season,
                round=round,
                error=str(e),
            )
            raise FastF1Error(f"Failed to get event {season}-{round}: {e}") from e

        sessions: list[str] = []
        for name in _SESSION_CANDIDATES:
            try:
                event.get_session_name(name)
                sessions.append(name)
            except ValueError:
                continue
        self._logger.info(
            "fastf1.available_sessions.done",
            season=season,
            round=round,
            sessions=sessions,
        )
        return tuple(sessions)

    # ------------------------------------------------------------------
    # Session complète
    # ------------------------------------------------------------------
    def get_session(
        self,
        season: int,
        round: int,
        session_name: str,
        *,
        load_laps: bool = True,
        load_telemetry: bool = True,
        load_weather: bool = True,
    ) -> FastF1SessionResult:
        session = self._load_session(
            season,
            round,
            session_name,
            load_laps=load_laps,
            load_telemetry=load_telemetry,
            load_weather=load_weather,
        )
        session_info = self._build_session_info(session)
        laps = self._build_laps(session) if load_laps else ()
        telemetry = self._build_telemetry(session) if load_telemetry else ()
        weather = self._build_weather(session) if load_weather else ()
        drivers = self._build_drivers(session)
        results_df = self._build_results(session)
        result = FastF1SessionResult(
            session_info=session_info,
            laps=laps,
            telemetry=telemetry,
            weather=weather,
            drivers=drivers,
            results_df=results_df,
        )

        # --- NOUVEAU: Sauvegarde brute auto ---
        if self._raw_store is not None:
            self._save_raw_data(season, round, session_name, result)

        return result

    # ------------------------------------------------------------------
    # Builders modèles
    # ------------------------------------------------------------------
    def _build_session_info(self, session: fastf1.core.Session) -> FastF1SessionInfo:
        date_end = getattr(session, "date_end", None)
        gmt_offset = getattr(session, "gmt_offset", None)
        has_end = date_end is not None and pd.notna(date_end)
        # FastF1 event may have round_number as attribute or dict key
        round_num = getattr(session.event, "round_number", None)
        if round_num is None:
            round_num = session.event.get("RoundNumber", 0)
        # session_type may be attribute or dict key
        session_type = getattr(session, "session_type", None)
        if session_type is None:
            session_type = getattr(session, "SessionType", "Unknown")
        return FastF1SessionInfo(
            season=int(session.event.year),
            round=int(round_num),
            session_name=str(session.name),
            session_type=str(session_type),
            date_start=self._to_utc(session.date),
            date_end=self._to_utc(date_end) if has_end else None,
            gmt_offset=str(gmt_offset) if gmt_offset is not None else None,
            circuit_short_name=self._clean_str(session.event.get("CircuitShortName")),
            country=self._clean_str(session.event.get("Country")),
            location=self._clean_str(session.event.get("Location")),
        )

    def _build_laps(self, session: fastf1.core.Session) -> tuple[FastF1Lap, ...]:
        if session.laps is None or session.laps.empty:
            return ()
        laps: list[FastF1Lap] = []
        for _, lap in session.laps.iterlaps():
            try:
                laps.append(
                    FastF1Lap(
                        driver=self._clean_str(lap.get("Driver")) or "",
                        lap_number=int(lap["LapNumber"]),
                        lap_time=self._to_seconds(lap.get("LapTime")),
                        sector_1_time=self._to_seconds(lap.get("Sector1Time")),
                        sector_2_time=self._to_seconds(lap.get("Sector2Time")),
                        sector_3_time=self._to_seconds(lap.get("Sector3Time")),
                        compound=self._clean_str(lap.get("Compound")),
                        tyre_life=self._safe_int(lap.get("TyreLife")),
                        fresh_tyre=self._safe_bool(lap.get("FreshTyre")),
                        is_pit_out=self._to_bool_or_none(lap.get("PitOutTime")),
                        is_pit_in=self._to_bool_or_none(lap.get("PitInTime")),
                        speed_trap=self._safe_float(lap.get("SpeedST")),
                        speed_fl=self._safe_float(lap.get("SpeedFL")),
                        speed_st=self._safe_float(lap.get("SpeedST")),
                        stint=self._safe_int(lap.get("Stint")),
                        track_status=self._clean_str(lap.get("TrackStatus")),
                        lap_start_time=self._to_datetime(lap.get("LapStartTime")),
                        lap_start_date=self._to_datetime(lap.get("LapStartDate")),
                    )
                )
            except Exception as e:
                self._logger.warning(
                    "fastf1.lap.parse_failed",
                    error=str(e),
                    driver=lap.get("Driver"),
                )
                continue
        return tuple(laps)

    def _build_telemetry(self, session: fastf1.core.Session) -> tuple[FastF1Telemetry, ...]:
        if session.laps is None or session.laps.empty:
            return ()
        telemetry_list: list[FastF1Telemetry] = []
        interval = pd.Timedelta(seconds=1.0 / self._downsample_hz)
        for driver in session.drivers:
            try:
                driver_laps = session.laps.pick_drivers(driver)
                if driver_laps is None or driver_laps.empty:
                    continue
                tel = driver_laps.get_telemetry()
                if tel is None or len(tel) == 0:
                    continue
                squared = self._prepare_telemetry_frame(tel, interval)
                for _, row in squared.iterrows():
                    telemetry_list.append(
                        FastF1Telemetry(
                            driver=str(driver),
                            lap_number=self._safe_int(row.get("LapNumber")) or 0,
                            time=self._telemetry_time(row),
                            x=self._safe_float(row.get("X")),
                            y=self._safe_float(row.get("Y")),
                            z=self._safe_float(row.get("Z")),
                            speed=self._safe_float(row.get("Speed")),
                            throttle=self._safe_float(row.get("Throttle")),
                            brake=self._safe_float(row.get("Brake")),
                            gear=self._safe_int(row.get("nGear")),
                            rpm=self._safe_float(row.get("RPM")),
                            drs=self._safe_int(row.get("DRS")),
                        )
                    )
            except Exception as e:
                self._logger.warning(
                    "fastf1.telemetry.parse_failed",
                    driver=driver,
                    error=str(e),
                )
                continue
        return tuple(telemetry_list)

    @staticmethod
    def _prepare_telemetry_frame(tel: pd.DataFrame, interval: pd.Timedelta) -> pd.DataFrame:
        wanted = [c for c in _TELEMETRY_COLUMNS if c in tel.columns]
        frame = tel[wanted].copy()
        for col in wanted:
            if col not in ("Time", "Date"):
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
        first_time = frame["Time"].iloc[0] if "Time" in frame.columns else None
        if isinstance(first_time, pd.Timedelta):
            frame = (
                frame.set_index("Time").resample(interval).interpolate(method="time").reset_index()
            )
        return frame

    @staticmethod
    def _telemetry_time(row: pd.Series) -> datetime:
        value = row.get("Time")
        if value is None or pd.isna(value):
            value = row.get("Date")
        converted = FastF1Client._to_datetime(value)
        return converted if converted is not None else _EPOCH_START

    def _build_weather(self, session: fastf1.core.Session) -> tuple[FastF1Weather, ...]:
        if session.weather_data is None or session.weather_data.empty:
            return ()
        weather_list: list[FastF1Weather] = []
        for _, row in session.weather_data.iterrows():
            try:
                weather_list.append(
                    FastF1Weather(
                        time=self._to_datetime(row.get("Time")) or _EPOCH_START,
                        air_temp=self._safe_float(row.get("AirTemp")),
                        track_temp=self._safe_float(row.get("TrackTemp")),
                        humidity=self._safe_float(row.get("Humidity")),
                        wind_speed=self._safe_float(row.get("WindSpeed")),
                        wind_direction=self._safe_float(row.get("WindDirection")),
                        pressure=self._safe_float(row.get("Pressure")),
                        rain=bool(self._safe_bool(row.get("Rainfall"))),
                    )
                )
            except Exception as e:
                self._logger.warning("fastf1.weather.parse_failed", error=str(e))
                continue
        return tuple(weather_list)

    def _build_drivers(self, session: fastf1.core.Session) -> tuple[FastF1DriverInfo, ...]:
        drivers: list[FastF1DriverInfo] = []
        for driver_num in session.drivers:
            try:
                info = session.get_driver(driver_num)
                abbr = self._clean_str(info.get("Abbreviation"))
                drivers.append(
                    FastF1DriverInfo(
                        driver_number=int(driver_num),
                        broadcast_name=self._clean_str(info.get("BroadcastName")) or "",
                        abbreviation=abbr,
                        full_name=self._clean_str(info.get("FullName")),
                        team_name=self._clean_str(info.get("TeamName")),
                        team_color=self._clean_str(info.get("TeamColour")),
                        headshot_url=self._clean_str(info.get("HeadshotUrl")),
                        country_code=self._clean_str(info.get("CountryCode")),
                    )
                )
            except Exception as e:
                self._logger.warning(
                    "fastf1.driver.parse_failed",
                    driver=driver_num,
                    error=str(e),
                )
                continue
        return tuple(drivers)

    def _build_results(self, session: fastf1.core.Session) -> list[dict[str, Any]]:
        results = getattr(session, "results", None)
        if results is None or results.empty:
            return []
        try:
            records: list[dict[str, Any]] = results.to_dict(orient="records")
            return records
        except Exception as e:
            self._logger.warning("fastf1.results.parse_failed", error=str(e))
            return []

    # ------------------------------------------------------------------
    # Helpers conversion
    # ------------------------------------------------------------------
    @staticmethod
    def _clean_str(value: Any) -> str | None:
        if value is None or pd.isna(value):
            return None
        text = str(value).strip()
        return text if text else None

    @staticmethod
    def _to_seconds(value: Any) -> float | None:
        if value is None or pd.isna(value):
            return None
        if isinstance(value, pd.Timedelta):
            return float(value.total_seconds())
        if isinstance(value, (int, float)):
            return float(value)
        return None

    @staticmethod
    def _to_datetime(value: Any) -> datetime | None:
        if value is None or pd.isna(value):
            return None
        if isinstance(value, pd.Timestamp):
            return _tz_aware(cast(datetime, value.to_pydatetime()))
        if isinstance(value, datetime):
            return _tz_aware(value)
        if isinstance(value, pd.Timedelta):
            return _EPOCH_START + timedelta(seconds=float(value.total_seconds()))
        if isinstance(value, (int, float)):
            return _EPOCH_START + timedelta(seconds=float(value))
        if isinstance(value, str):
            return _parse_iso(value)
        return None

    @staticmethod
    def _to_bool_or_none(value: Any) -> bool | None:
        """True si un timestamp est présent (arrêt au stand), False si NaT."""
        if value is None:
            return None
        return bool(pd.notna(value))

    @staticmethod
    def _safe_float(value: Any) -> float | None:
        if value is None or pd.isna(value):
            return None
        try:
            return float(value)
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _safe_int(value: Any) -> int | None:
        if value is None or pd.isna(value):
            return None
        try:
            return int(value)
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _safe_bool(value: Any) -> bool | None:
        if value is None or pd.isna(value):
            return None
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.lower() in ("true", "1", "yes")
        return bool(value)

    # ------------------------------------------------------------------
    # Sauvegarde brute (DATA-006)
    # ------------------------------------------------------------------
    def _save_raw_data(
        self,
        season: int,
        round: int,
        session_name: str,
        result: FastF1SessionResult,
    ) -> None:
        """Sauvegarde les données brutes FastF1 via le repository unifié."""
        if self._raw_store is None:
            return
        race_context = self._build_race_context(season, round)
        if race_context is None:
            self._logger.warning("fastf1.raw_store.skip_no_context", season=season, round=round)
            return

        canonical_name = self._to_canonical_session_name(session_name)
        params = {"session": canonical_name}

        # 1. Laps -> Parquet (volumineux)
        if result.laps:
            laps_payload = [lap.model_dump() for lap in result.laps]
            self._raw_store.save(
                source="fastf1",
                endpoint="laps",
                params=params,
                payload=laps_payload,
                race_context=race_context,
                session_name=canonical_name,
                availability=DataAvailability.AVAILABLE,
                format="parquet",
            )

        # 2. Telemetry -> Parquet (tres volumineux)
        if result.telemetry:
            telemetry_df = pd.DataFrame([t.model_dump() for t in result.telemetry])
            self._raw_store.save(
                source="fastf1",
                endpoint="telemetry",
                params=params,
                payload=telemetry_df,
                race_context=race_context,
                session_name=canonical_name,
                availability=DataAvailability.AVAILABLE,
                format="parquet",
            )

        # 3. Weather -> JSON
        if result.weather:
            weather_payload = [w.model_dump() for w in result.weather]
            self._raw_store.save(
                source="fastf1",
                endpoint="weather",
                params=params,
                payload=weather_payload,
                race_context=race_context,
                session_name=canonical_name,
                availability=DataAvailability.AVAILABLE,
                format="json",
            )

        # 4. Drivers -> JSON
        if result.drivers:
            drivers_payload = [d.model_dump() for d in result.drivers]
            self._raw_store.save(
                source="fastf1",
                endpoint="drivers",
                params=params,
                payload=drivers_payload,
                race_context=race_context,
                session_name=canonical_name,
                availability=DataAvailability.AVAILABLE,
                format="json",
            )

        # 5. Session info -> JSON
        session_info_payload = [result.session_info.model_dump()]
        self._raw_store.save(
            source="fastf1",
            endpoint="session_info",
            params=params,
            payload=session_info_payload,
            race_context=race_context,
            session_name=canonical_name,
            availability=DataAvailability.AVAILABLE,
            format="json",
        )

        # 6. Results -> JSON (for target data)
        if result.results_df:
            results_payload = result.results_df
            self._raw_store.save(
                source="fastf1",
                endpoint="results",
                params=params,
                payload=results_payload,
                race_context=race_context,
                session_name=canonical_name,
                availability=DataAvailability.AVAILABLE,
                format="json",
            )

    def _build_race_context(self, season: int, round: int) -> RaceContext | None:
        """Construit RaceContext via calendrier si dispo, sinon minimal."""
        if self._calendar is not None:
            try:
                event = self._calendar.get_race(season, round)
                return RaceContext(
                    season=event.season,
                    round=event.round,
                    grand_prix=event.grand_prix,
                    country=event.country,
                    circuit=event.circuit,
                    start=event.start,
                    end=event.end,
                    has_sprint=event.has_sprint,
                    prediction_timestamp=datetime.now(UTC),
                )
            except Exception:
                pass
        # Fallback minimal
        return RaceContext(
            season=season,
            round=round,
            grand_prix=f"round-{round}",
            country="unknown",
            circuit="unknown",
            start=datetime.now(UTC),
            end=datetime.now(UTC),
            prediction_timestamp=datetime.now(UTC),
        )

    def _to_canonical_session_name(self, session_name: str) -> str:
        """FastF1 'Practice 1' -> 'FP1', 'Qualifying' -> 'Qualifying', etc."""
        mapping = {
            "Practice 1": "FP1",
            "Practice 2": "FP2",
            "Practice 3": "FP3",
            "Sprint Qualifying": "Sprint Qualifying",
            "Sprint Shootout": "Sprint Shootout",
            "Sprint": "Sprint",
            "Qualifying": "Qualifying",
            "Race": "Race",
        }
        return mapping.get(session_name, session_name)

    # ------------------------------------------------------------------
    # Méthodes bas niveau
    # ------------------------------------------------------------------
    def get_laps(self, season: int, round: int, session_name: str) -> tuple[FastF1Lap, ...]:
        session = self._load_session(
            season, round, session_name, load_telemetry=False, load_weather=False
        )
        return self._build_laps(session)

    def get_telemetry(
        self, season: int, round: int, session_name: str, driver: str | None = None
    ) -> tuple[FastF1Telemetry, ...]:
        session = self._load_session(
            season, round, session_name, load_laps=False, load_weather=False
        )
        all_telemetry = self._build_telemetry(session)
        if driver is not None:
            return tuple(t for t in all_telemetry if t.driver == driver)
        return all_telemetry

    def get_weather(self, season: int, round: int, session_name: str) -> tuple[FastF1Weather, ...]:
        session = self._load_session(
            season, round, session_name, load_laps=False, load_telemetry=False
        )
        return self._build_weather(session)

    def get_drivers(self, season: int, round: int) -> tuple[FastF1DriverInfo, ...]:
        session = self._load_session(
            season, round, "FP1", load_laps=False, load_telemetry=False, load_weather=False
        )
        return self._build_drivers(session)
