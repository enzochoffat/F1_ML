"""DATA-004 — Client OpenF1 : appels HTTP, reprise, pacing, anti-leakage.

Responsabilités du client (et rien d'autre) :
- effectuer les appels HTTP vers api.openf1.org avec timeout, retries et
  pacing applicatif respectant le tier gratuit (3 req/s, 30 req/min) ;
- distinguer chaque situation : réponse vide, données partielles, erreur
  réseau, accès refusé, données non encore publiées ;
- retourner une enveloppe homogène : toutes les méthodes ``get_*``
  renvoient une ``OpenF1Data`` (models pydantic + statut explicite) ;
- borner temporellement les données via ``as_of`` (aucune donnée
  postérieure à l'heure de prédiction ne transite par le client) ;
- stocker les réponses brutes via ``OpenF1RawStore`` et réutiliser le
  cache local dès que possible.

Le client ne calcule aucune feature et ne fait aucune prédiction.
Sans jeton live (défaut), le mode est dégradé : les données live renvoient
``AUTH_REQUIRED`` plutôt qu'une erreur fatale.

Remarques API (openf1.org) : pas de pagination ; ``meeting_key`` /
``session_key`` acceptent la valeur ``"latest"`` ; meetings/sessions sont
mis à jour uniquement à minuit UTC ; ``session_result`` et
``starting_grid`` sont publiés quelques minutes après les résultats
officiels ; le filtrage serveur supporte les opérateurs ``=``, ``>=``,
``<=``, ``>``, ``<`` (tout attribut sauf les tableaux).
"""

from __future__ import annotations

import random
import threading
import time
from collections import deque
from collections.abc import Callable, Collection
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, TypeVar, cast

import requests
from pydantic import ValidationError
from requests.adapters import HTTPAdapter
from structlog.stdlib import BoundLogger
from urllib3.util.retry import Retry

from f1_predict.config.logging import get_logger
from f1_predict.config.settings import DataSettings, Settings, get_settings
from f1_predict.data.openf1_raw_store import JsonOpenF1RawStore, OpenF1RawStore
from f1_predict.data.openf1_schemas import (
    DataAvailability,
    OpenF1AuthError,
    OpenF1Data,
    OpenF1DataError,
    OpenF1Driver,
    OpenF1Error,
    OpenF1Interval,
    OpenF1Lap,
    OpenF1Meeting,
    OpenF1Pit,
    OpenF1Position,
    OpenF1QueryError,
    OpenF1RaceControl,
    OpenF1Session,
    OpenF1SessionResult,
    OpenF1StartingGrid,
    OpenF1Stint,
    OpenF1UnavailableError,
    OpenF1Weather,
    _OpenF1Base,
)

__all__ = [
    "DEFAULT_RATE_LIMIT_RPM",
    "DEFAULT_RATE_LIMIT_RPS",
    "EndpointSpec",
    "OpenF1Client",
    "RateLimiter",
    "SESSION_STATUS_COMPLETED",
    "SESSION_STATUS_IN_PROGRESS",
    "SESSION_STATUS_UPCOMING",
    "SessionKeyRef",
]

TModel = TypeVar("TModel", bound=_OpenF1Base)

_DEFAULT_USER_AGENT = "f1-predict-ai/0.1.0"
_RETRIABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_PERMANENT_AUTH_CODES = frozenset({401, 403})
_PERMANENT_QUERY_CODES = frozenset({400, 404})
_JITTER_MAX_SECONDS = 0.5

DEFAULT_RATE_LIMIT_RPS = 2.5
DEFAULT_RATE_LIMIT_RPM = 25

SESSION_STATUS_COMPLETED = "completed"
SESSION_STATUS_IN_PROGRESS = "in_progress"
SESSION_STATUS_UPCOMING = "upcoming"

SessionKeyRef = int | Literal["latest"]


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _real_sleep(seconds: float) -> None:
    time.sleep(max(0.0, seconds))


def _require_aware(value: datetime, name: str = "as_of") -> datetime:
    """Rejette les datetime naïfs (même règle que next_race/calendar)."""
    if not isinstance(value, datetime):
        raise ValueError(f"{name} must be a datetime")
    if value.tzinfo is None:
        raise ValueError(f"{name} must be timezone-aware")
    return value


# ---------------------------------------------------------------------------
# Rate limiter (pacing côté client)
# ---------------------------------------------------------------------------
class RateLimiter:
    """Pacing applicatif : min 1/rps entre requêtes et fenêtre glissante rpm.

    Les seuils par défaut couvrent le tier gratuit OpenF1 (3 req/s et
    30 req/min). Le lock rend le comportement sûr en multi-threads ; les
    tests injectent une horloge avancée par le ``sleep_fn`` pour rester
    déterministes.
    """

    def __init__(
        self,
        *,
        rps: float,
        rpm: int,
        clock: Callable[[], datetime] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        if rps <= 0:
            raise ValueError("rps must be > 0")
        if rpm <= 0:
            raise ValueError("rpm must be > 0")
        self._rps = float(rps)
        self._rpm = int(rpm)
        self._clock = clock if clock is not None else _utc_now
        self._sleep_fn = sleep_fn if sleep_fn is not None else _real_sleep
        self._min_interval = 1.0 / self._rps
        self._lock = threading.Lock()
        self._last: datetime | None = None
        self._window: deque[datetime] = deque()

    def acquire(self) -> None:
        """Bloque éventuellement puis inscrit un nouveau créneau."""
        with self._lock:
            while True:
                self._prune_window()
                wait = self._compute_wait()
                if wait <= 0.0:
                    break
                self._sleep_fn(wait)
            stamp = self._clock()
            self._last = stamp
            self._window.append(stamp)

    def _prune_window(self) -> None:
        now = self._clock()
        while self._window and (now - self._window[0]).total_seconds() > 60.0:
            self._window.popleft()

    def _compute_wait(self) -> float:
        now = self._clock()
        wait = 0.0
        if self._last is not None:
            wait = max(wait, self._min_interval - (now - self._last).total_seconds())
        if len(self._window) >= self._rpm and self._window:
            wait = max(wait, 60.0 - (now - self._window[0]).total_seconds() + 0.001)
        return wait


# ---------------------------------------------------------------------------
# Spécifications par endpoint
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EndpointSpec:
    """Description statique d'un endpoint OpenF1."""

    schema: type[_OpenF1Base]
    as_of_field: str | None = None
    driver_scoped: bool = False


_ENDPOINT_SPECS: dict[str, EndpointSpec] = {
    "meetings": EndpointSpec(schema=OpenF1Meeting),
    "sessions": EndpointSpec(schema=OpenF1Session, as_of_field="date_start"),
    "drivers": EndpointSpec(schema=OpenF1Driver, driver_scoped=True),
    "laps": EndpointSpec(schema=OpenF1Lap, as_of_field="date_start", driver_scoped=True),
    "position": EndpointSpec(schema=OpenF1Position, as_of_field="date", driver_scoped=True),
    "intervals": EndpointSpec(schema=OpenF1Interval, as_of_field="date", driver_scoped=True),
    "stints": EndpointSpec(schema=OpenF1Stint, driver_scoped=True),
    "pit": EndpointSpec(schema=OpenF1Pit, as_of_field="date", driver_scoped=True),
    "weather": EndpointSpec(schema=OpenF1Weather, as_of_field="date"),
    "race_control": EndpointSpec(schema=OpenF1RaceControl, as_of_field="date"),
    "session_result": EndpointSpec(schema=OpenF1SessionResult, driver_scoped=True),
    "starting_grid": EndpointSpec(schema=OpenF1StartingGrid, driver_scoped=True),
}


def _parse_retry_after(value: Any) -> float | None:
    """Retry-After en secondes entières ; HTTP-date et valeurs folles ignorées."""
    if isinstance(value, str):
        try:
            seconds = float(value.strip())
        except ValueError:
            return None
        if seconds > 0 and seconds < 3600.0:
            return seconds
    return None


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------
class OpenF1Client:
    """Client OpenF1 : méthodes métier explicites, erreurs et statuts typés.

    Aucun autre module du projet ne doit parler à l'API OpenF1 directement.
    Toutes les méthodes renvoient une ``OpenF1Data`` ; les erreurs réseau /
    auth / query sont normalisées en statut (jamais levées en aval) pour
    laisser le pipeline décider du comportement sans crasher.
    """

    def __init__(
        self,
        *,
        base_url: str = "https://api.openf1.org/v1",
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        backoff_seconds: float = 1.0,
        backoff_max_seconds: float = 30.0,
        rate_limit_rps: float = DEFAULT_RATE_LIMIT_RPS,
        rate_limit_rpm: int = DEFAULT_RATE_LIMIT_RPM,
        rate_limiter: RateLimiter | None = None,
        max_records: int = 200_000,
        raw_store: OpenF1RawStore | None = None,
        live_token: str | None = None,
        session: requests.Session | None = None,
        clock: Callable[[], datetime] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        jitter_fn: Callable[[float, float], float] | None = None,
        logger: BoundLogger | None = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if max_records < 1:
            raise ValueError("max_records must be >= 1")

        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = float(timeout_seconds)
        self._max_retries = int(max_retries)
        self._backoff_seconds = max(0.0, float(backoff_seconds))
        self._backoff_max_seconds = max(0.0, float(backoff_max_seconds))
        self._max_records = int(max_records)
        self._raw_store = raw_store
        self._logger = logger if logger is not None else get_logger(__name__)
        self._clock = clock if clock is not None else _utc_now
        self._sleep_fn = sleep_fn if sleep_fn is not None else _real_sleep
        self._jitter_fn = jitter_fn if jitter_fn is not None else random.uniform
        self._auth_headers = {"Authorization": f"Bearer {live_token}"} if live_token else None
        self._session = session if session is not None else self._build_session()
        self._limiter = (
            rate_limiter
            if rate_limiter is not None
            else RateLimiter(
                rps=rate_limit_rps,
                rpm=rate_limit_rpm,
                clock=self._clock,
                sleep_fn=self._sleep_fn,
            )
        )
        self._logger.debug(
            "openf1.client.initialized",
            base_url=self._base_url,
            timeout_seconds=self._timeout_seconds,
            max_retries=self._max_retries,
            live_enabled=self.live_enabled,
        )

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        raw_store: OpenF1RawStore | None = None,
    ) -> OpenF1Client:
        """Construit le client à partir de la configuration centralisée."""
        eff = settings if settings is not None else get_settings()
        data: DataSettings = eff.data
        store = raw_store
        if store is None and data.openf1_store_enabled:
            store = JsonOpenF1RawStore(
                data.raw_dir / "openf1",
                cache_max_age_hours=data.openf1_cache_max_age_hours,
            )
        return cls(
            base_url=data.openf1_base_url,
            timeout_seconds=data.openf1_timeout_seconds,
            max_retries=data.openf1_max_retries,
            backoff_seconds=data.openf1_retry_backoff_seconds,
            backoff_max_seconds=data.openf1_retry_backoff_max_seconds,
            rate_limit_rps=data.openf1_rate_limit_rps,
            rate_limit_rpm=data.openf1_rate_limit_rpm,
            max_records=data.openf1_max_records,
            raw_store=store,
            live_token=(
                data.openf1_live_token.get_secret_value()
                if data.openf1_live_enabled and data.openf1_live_token is not None
                else None
            ),
        )

    @property
    def live_enabled(self) -> bool:
        return self._auth_headers is not None

    @staticmethod
    def _build_session() -> requests.Session:
        """Session HTTP réutilisable ; retry HTTP laissé à la couche client."""
        session = requests.Session()
        session.headers["User-Agent"] = _DEFAULT_USER_AGENT
        adapter = HTTPAdapter(max_retries=Retry(total=0, allowed_methods=frozenset(["GET"])))
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        return session

    # ------------------------------------------------------------------
    # Bas niveau : requête HTTP unique + reprise
    # ------------------------------------------------------------------
    def _backoff_for(self, attempt: int, retry_after: float | None) -> float:
        base = min(
            self._backoff_max_seconds,
            self._backoff_seconds * (2 ** (attempt - 1)),
        )
        delay = base + self._jitter_fn(0.0, _JITTER_MAX_SECONDS)
        if retry_after is not None:
            delay = max(retry_after, delay)
        return float(delay)

    def _get(
        self, endpoint: str, params: dict[str, str]
    ) -> tuple[list[dict[str, Any]], datetime, float]:
        """Une requête GET (avec reprise) ; lève les erreurs typées.

        Retourne ``(payload, retrieved_at, duration_ms)``.
        """
        url = f"{self._base_url}/{endpoint.lstrip('/')}"
        started = self._clock()
        self._logger.info(
            "openf1.request.start",
            endpoint=endpoint,
            params=dict(params),
            attempt_max=self._max_retries + 1,
        )
        attempts = self._max_retries + 1
        last_error: str | None = None
        retry_after: float | None = None
        for attempt in range(1, attempts + 1):
            self._limiter.acquire()
            try:
                response = self._session.get(
                    url,
                    params=params or None,
                    timeout=self._timeout_seconds,
                    headers=self._auth_headers,
                )
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < attempts:
                    self._logger.warning(
                        "openf1.request.retry",
                        endpoint=endpoint,
                        attempt=attempt,
                        attempts=attempts,
                        reason="network",
                        error=last_error,
                    )
                    self._sleep_fn(self._backoff_for(attempt, None))
                continue
            status = int(response.status_code)
            if status == 200:
                try:
                    payload = response.json()
                except ValueError as exc:
                    last_error = f"invalid JSON: {exc}"
                    if attempt < attempts:
                        self._logger.warning(
                            "openf1.request.retry",
                            endpoint=endpoint,
                            attempt=attempt,
                            attempts=attempts,
                            reason="json",
                            status=status,
                        )
                        self._sleep_fn(self._backoff_for(attempt, None))
                    continue
                if not isinstance(payload, list):
                    raise OpenF1DataError(
                        f"OpenF1 {endpoint}: JSON array attendu, reçu {type(payload).__name__}"
                    )
                if len(payload) > self._max_records:
                    raise OpenF1DataError(
                        f"OpenF1 {endpoint}: réponse de {len(payload)} lignes "
                        f"dépasse openf1_max_records={self._max_records}"
                    )
                finished = self._clock()
                self._logger.info(
                    "openf1.request.done",
                    endpoint=endpoint,
                    params=dict(params),
                    n_records=len(payload),
                    elapsed_ms=round((finished - started).total_seconds() * 1000.0, 3),
                )
                return payload, finished, (finished - started).total_seconds() * 1000.0
            if status in _PERMANENT_QUERY_CODES:
                raise OpenF1QueryError(
                    f"OpenF1 HTTP {status} pour /{endpoint} (params={params}) : "
                    f"{response.text[:300]}"
                )
            if status in _PERMANENT_AUTH_CODES:
                self._logger.warning(
                    "openf1.auth.required",
                    endpoint=endpoint,
                    status=status,
                    live_enabled=self.live_enabled,
                )
                raise OpenF1AuthError(f"OpenF1 {endpoint}: accès live requis (HTTP {status})")
            if status in _RETRIABLE_STATUS_CODES:
                retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                last_error = f"HTTP {status}"
                if attempt < attempts:
                    self._logger.warning(
                        "openf1.request.retry",
                        endpoint=endpoint,
                        attempt=attempt,
                        attempts=attempts,
                        reason="status",
                        status=status,
                        retry_after=retry_after,
                    )
                    self._sleep_fn(self._backoff_for(attempt, retry_after))
                continue
            raise OpenF1UnavailableError(
                f"OpenF1 HTTP {status} (non-retriable) pour /{endpoint} (params={params})"
            )
        raise OpenF1UnavailableError(
            f"OpenF1 /{endpoint}: épuisement après {attempts} tentatives "
            f"(dernier échec: {last_error})"
        )

    # ------------------------------------------------------------------
    # Moteur générique : cache, parsing, filtrage as_of, persistance
    # ------------------------------------------------------------------
    def _parse_rows(
        self, payload: list[dict[str, Any]], schema: type[TModel]
    ) -> tuple[tuple[TModel, ...], int, frozenset[str]]:
        """Normalise sans perte : lignes invalides comptées, extras notés."""
        records: list[TModel] = []
        skipped = 0
        unknown: set[str] = set()
        for row in payload:
            try:
                record = schema.model_validate(row)
            except ValidationError as exc:
                skipped += 1
                self._logger.warning(
                    "openf1.parse.skipped",
                    endpoint=getattr(schema, "__name__", str(schema)),
                    error=str(exc)[:400],
                )
                continue
            extra = record.extra_fields()
            if extra:
                unknown |= set(extra)
            records.append(record)
        if skipped:
            self._logger.warning(
                "openf1.parse.skipped_total",
                endpoint=getattr(schema, "__name__", str(schema)),
                n=skipped,
            )
        if unknown:
            self._logger.warning(
                "openf1.schema.unknown_fields",
                endpoint=getattr(schema, "__name__", str(schema)),
                fields=sorted(unknown),
            )
        return tuple(records), skipped, frozenset(unknown)

    def _apply_as_of(
        self,
        records: tuple[TModel, ...],
        as_of: datetime | None,
        field: str | None,
    ) -> tuple[tuple[TModel, ...], int]:
        """Défense en profondeur : aucun enregistrement vérifié > as_of ne sort."""
        if as_of is None or field is None:
            return records, 0
        kept: list[TModel] = []
        dropped = 0
        for record in records:
            timestamp = getattr(record, field, None)
            if timestamp is None or timestamp > as_of:
                dropped += 1
                continue
            kept.append(record)
        if dropped:
            self._logger.info(
                "openf1.leakage.filtered", field=field, dropped=dropped, kept=len(kept)
            )
        return tuple(kept), dropped

    @staticmethod
    def _driver_coverage(
        records: tuple[TModel, ...], expected: Collection[int] | None
    ) -> float | None:
        if not expected:
            return None
        expected_set = set(expected)
        found = {
            driver
            for record in records
            if (driver := getattr(record, "driver_number", None)) is not None
        }
        return len(found & expected_set) / len(expected_set)

    def _derive_availability(
        self,
        records: tuple[TModel, ...],
        coverage: float | None,
    ) -> tuple[DataAvailability, float | None]:
        if not records:
            return DataAvailability.EMPTY, coverage
        if coverage is not None and coverage < 1.0:
            return DataAvailability.PARTIAL, coverage
        return DataAvailability.AVAILABLE, coverage

    def _wrap(
        self,
        *,
        endpoint: str,
        params: dict[str, str],
        retrieved_at: datetime,
        availability: DataAvailability,
        records: tuple[TModel, ...] = (),
        unknown_fields: tuple[str, ...] = (),
        skipped_rows: int = 0,
        driver_coverage: float | None = None,
        cached: bool = False,
        error: str | None = None,
    ) -> OpenF1Data:
        return OpenF1Data(
            endpoint=endpoint,
            params=dict(params),
            retrieved_at=retrieved_at,
            availability=availability,
            records=records,
            unknown_fields=unknown_fields,
            skipped_rows=skipped_rows,
            driver_coverage=driver_coverage,
            cached=cached,
            error=error,
        )

    def _fetch(
        self,
        endpoint: str,
        params: dict[str, str],
        *,
        as_of: datetime | None = None,
        as_of_field: str | None = None,
        expected_drivers: Collection[int] | None = None,
        refresh: bool = False,
        retrieval_year: int | None = None,
    ) -> OpenF1Data:
        spec = _ENDPOINT_SPECS[endpoint]
        schema = cast(type[_OpenF1Base], spec.schema)
        eff_as_of_field = as_of_field if as_of_field is not None else spec.as_of_field
        session_part: str | None = params.get("session_key")
        if self._raw_store is not None and not refresh:
            doc = self._raw_store.load(endpoint, params, session_key=session_part)
            if doc is not None:
                records, skipped, unknown = self._parse_rows(doc.payload, schema)
                records, _dropped = self._apply_as_of(records, as_of, eff_as_of_field)
                coverage = self._driver_coverage(records, expected_drivers)
                availability, coverage = self._derive_availability(records, coverage)
                try:
                    retrieved_at = datetime.fromisoformat(str(doc.meta["retrieved_at"]))
                except (KeyError, ValueError):
                    retrieved_at = self._clock()
                summary = self._summary(endpoint, params, availability, len(records), True)
                self._logger.info("openf1.fetch.cached", **summary)
                return self._wrap(
                    endpoint=endpoint,
                    params=params,
                    retrieved_at=retrieved_at,
                    availability=availability,
                    records=records,
                    unknown_fields=tuple(sorted(unknown)),
                    skipped_rows=skipped,
                    driver_coverage=coverage,
                    cached=True,
                )

        try:
            payload, retrieved_at, duration_ms = self._get(endpoint, params)
        except OpenF1AuthError as exc:
            self._logger.info(
                "openf1.fetch.unavailable",
                endpoint=endpoint,
                availability=DataAvailability.AUTH_REQUIRED.value,
                error=str(exc),
            )
            return self._wrap(
                endpoint=endpoint,
                params=params,
                retrieved_at=self._clock(),
                availability=DataAvailability.AUTH_REQUIRED,
                error=str(exc),
            )
        except OpenF1Error as exc:
            self._logger.warning(
                "openf1.fetch.unavailable",
                endpoint=endpoint,
                availability=DataAvailability.UNAVAILABLE.value,
                error=str(exc),
            )
            return self._wrap(
                endpoint=endpoint,
                params=params,
                retrieved_at=self._clock(),
                availability=DataAvailability.UNAVAILABLE,
                error=str(exc),
            )

        records, skipped, unknown = self._parse_rows(payload, schema)
        records, _dropped = self._apply_as_of(records, as_of, eff_as_of_field)
        coverage = self._driver_coverage(records, expected_drivers)
        availability, coverage = self._derive_availability(records, coverage)

        meeting_key: int | None = None
        raw_meeting = params.get("meeting_key")
        if raw_meeting is not None and raw_meeting != "latest":
            meeting_key = int(raw_meeting)

        if self._raw_store is not None:
            self._raw_store.save(
                endpoint,
                params,
                payload,
                year=retrieval_year,
                meeting_key=meeting_key,
                session_key=session_part,
                retrieved_at=retrieved_at,
                availability=availability,
                duration_ms=duration_ms,
            )

        self._logger.info(
            "openf1.fetch.done",
            **self._summary(endpoint, params, availability, len(records), False),
        )
        return self._wrap(
            endpoint=endpoint,
            params=params,
            retrieved_at=retrieved_at,
            availability=availability,
            records=records,
            unknown_fields=tuple(sorted(unknown)),
            skipped_rows=skipped,
            driver_coverage=coverage,
        )

    def _summary(
        self,
        endpoint: str,
        params: dict[str, str],
        availability: DataAvailability,
        n_records: int,
        cached: bool,
    ) -> dict[str, Any]:
        return {
            "endpoint": endpoint,
            "params": dict(params),
            "availability": availability.value,
            "n_records": n_records,
            "cached": cached,
        }

    # ------------------------------------------------------------------
    # Méthodes P0
    # ------------------------------------------------------------------
    def get_meetings(
        self,
        year: int,
        country_name: str | None = None,
        *,
        refresh: bool = False,
    ) -> OpenF1Data[OpenF1Meeting]:
        """Grands Prix d'une saison (endpoint ``meetings``)."""
        params: dict[str, str] = {"year": str(year)}
        if country_name is not None:
            params["country_name"] = country_name
        return cast(
            OpenF1Data[OpenF1Meeting],
            self._fetch("meetings", params, refresh=refresh, retrieval_year=year),
        )

    def get_sessions(
        self,
        year: int,
        meeting_key: int | None = None,
        *,
        as_of: datetime | None = None,
        refresh: bool = False,
    ) -> OpenF1Data[OpenF1Session]:
        """Sessions d'une saison / d'un meeting (endpoint ``sessions``).

        Avec ``as_of``, filtre serveur ``date_start<=as_of`` + recalage
        client : seules les sessions démarrées à l'heure de prédiction.
        """
        params: dict[str, str] = {"year": str(year)}
        if meeting_key is not None:
            params["meeting_key"] = str(meeting_key)
        eff_as_of = _require_aware(as_of) if as_of is not None else None
        if eff_as_of is not None:
            params["date_start<="] = eff_as_of.astimezone(UTC).isoformat()
        return cast(
            OpenF1Data[OpenF1Session],
            self._fetch("sessions", params, as_of=eff_as_of, refresh=refresh, retrieval_year=year),
        )

    def get_drivers(
        self,
        session_key: SessionKeyRef,
        *,
        refresh: bool = False,
    ) -> OpenF1Data[OpenF1Driver]:
        """Pilotes engagés dans une session (endpoint ``drivers``)."""
        params = {"session_key": str(session_key)}
        return cast(OpenF1Data[OpenF1Driver], self._fetch("drivers", params, refresh=refresh))

    def get_laps(
        self,
        session_key: SessionKeyRef,
        *,
        driver_number: int | None = None,
        as_of: datetime | None = None,
        refresh: bool = False,
        expected_drivers: Collection[int] | None = None,
    ) -> OpenF1Data[OpenF1Lap]:
        """Temps au tour (endpoint ``laps``).

        Avec ``as_of``, filtre serveur ``date_start<=as_of`` : seuls les
        tours démarrés avant l'heure de prédiction.
        """
        params: dict[str, str] = {"session_key": str(session_key)}
        if driver_number is not None:
            params["driver_number"] = str(driver_number)
        eff_as_of = _require_aware(as_of) if as_of is not None else None
        if eff_as_of is not None:
            params["date_start<="] = eff_as_of.astimezone(UTC).isoformat()
        return cast(
            OpenF1Data[OpenF1Lap],
            self._fetch(
                "laps",
                params,
                as_of=eff_as_of,
                refresh=refresh,
                expected_drivers=expected_drivers,
            ),
        )

    def get_positions(
        self,
        session_key: SessionKeyRef,
        *,
        as_of: datetime | None = None,
        refresh: bool = False,
        expected_drivers: Collection[int] | None = None,
    ) -> OpenF1Data[OpenF1Position]:
        """Positions enregistrées pendant la session (endpoint ``position``)."""
        params: dict[str, str] = {"session_key": str(session_key)}
        eff_as_of = _require_aware(as_of) if as_of is not None else None
        if eff_as_of is not None:
            params["date<="] = eff_as_of.astimezone(UTC).isoformat()
        return cast(
            OpenF1Data[OpenF1Position],
            self._fetch(
                "position",
                params,
                as_of=eff_as_of,
                refresh=refresh,
                expected_drivers=expected_drivers,
            ),
        )

    def get_session_results(
        self,
        session_key: SessionKeyRef,
        *,
        refresh: bool = False,
        expected_drivers: Collection[int] | None = None,
    ) -> OpenF1Data[OpenF1SessionResult]:
        """Résultats publiés (endpoint ``session_result``).

        Une ``OpenF1Data(availability=EMPTY)`` signifie « pas encore
        publié » (aucune façon de distinguer autrement côté API) ;
        préférer ``get_session_results_safe`` avec ``as_of``.
        """
        params = {"session_key": str(session_key)}
        return cast(
            OpenF1Data[OpenF1SessionResult],
            self._fetch(
                "session_result",
                params,
                refresh=refresh,
                expected_drivers=expected_drivers,
            ),
        )

    def get_starting_grid(
        self,
        session_key: SessionKeyRef,
        *,
        refresh: bool = False,
        expected_drivers: Collection[int] | None = None,
    ) -> OpenF1Data[OpenF1StartingGrid]:
        """Grille de départ publiée (endpoint ``starting_grid``)."""
        params = {"session_key": str(session_key)}
        return cast(
            OpenF1Data[OpenF1StartingGrid],
            self._fetch(
                "starting_grid",
                params,
                refresh=refresh,
                expected_drivers=expected_drivers,
            ),
        )

    # ------------------------------------------------------------------
    # Méthodes P1
    # ------------------------------------------------------------------
    def get_intervals(
        self,
        session_key: SessionKeyRef,
        *,
        as_of: datetime | None = None,
        refresh: bool = False,
        expected_drivers: Collection[int] | None = None,
    ) -> OpenF1Data[OpenF1Interval]:
        """Écarts entre pilotes, courses uniquement (endpoint ``intervals``)."""
        params: dict[str, str] = {"session_key": str(session_key)}
        eff_as_of = _require_aware(as_of) if as_of is not None else None
        if eff_as_of is not None:
            params["date<="] = eff_as_of.astimezone(UTC).isoformat()
        return cast(
            OpenF1Data[OpenF1Interval],
            self._fetch(
                "intervals",
                params,
                as_of=eff_as_of,
                refresh=refresh,
                expected_drivers=expected_drivers,
            ),
        )

    def get_stints(
        self,
        session_key: SessionKeyRef,
        *,
        refresh: bool = False,
        expected_drivers: Collection[int] | None = None,
    ) -> OpenF1Data[OpenF1Stint]:
        """Relais et pneus utilisés (endpoint ``stints``)."""
        params = {"session_key": str(session_key)}
        return cast(
            OpenF1Data[OpenF1Stint],
            self._fetch("stints", params, refresh=refresh, expected_drivers=expected_drivers),
        )

    def get_pit_stops(
        self,
        session_key: SessionKeyRef,
        *,
        as_of: datetime | None = None,
        refresh: bool = False,
        expected_drivers: Collection[int] | None = None,
    ) -> OpenF1Data[OpenF1Pit]:
        """Arrêts aux stands (endpoint ``pit``) ; ``stop_duration`` absent
        avant le GP de Monza 2024."""
        params: dict[str, str] = {"session_key": str(session_key)}
        eff_as_of = _require_aware(as_of) if as_of is not None else None
        if eff_as_of is not None:
            params["date<="] = eff_as_of.astimezone(UTC).isoformat()
        return cast(
            OpenF1Data[OpenF1Pit],
            self._fetch(
                "pit",
                params,
                as_of=eff_as_of,
                refresh=refresh,
                expected_drivers=expected_drivers,
            ),
        )

    def get_weather(
        self,
        session_key: SessionKeyRef,
        *,
        as_of: datetime | None = None,
        refresh: bool = False,
    ) -> OpenF1Data[OpenF1Weather]:
        """Relevés météo piste (endpoint ``weather``)."""
        params: dict[str, str] = {"session_key": str(session_key)}
        eff_as_of = _require_aware(as_of) if as_of is not None else None
        if eff_as_of is not None:
            params["date<="] = eff_as_of.astimezone(UTC).isoformat()
        return cast(
            OpenF1Data[OpenF1Weather],
            self._fetch("weather", params, as_of=eff_as_of, refresh=refresh),
        )

    def get_race_control(
        self,
        session_key: SessionKeyRef,
        *,
        as_of: datetime | None = None,
        refresh: bool = False,
    ) -> OpenF1Data[OpenF1RaceControl]:
        """Événements de direction de course (endpoint ``race_control``)."""
        params: dict[str, str] = {"session_key": str(session_key)}
        eff_as_of = _require_aware(as_of) if as_of is not None else None
        if eff_as_of is not None:
            params["date<="] = eff_as_of.astimezone(UTC).isoformat()
        return cast(
            OpenF1Data[OpenF1RaceControl],
            self._fetch("race_control", params, as_of=eff_as_of, refresh=refresh),
        )

    # ------------------------------------------------------------------
    # Helpers anti-leakage et confort
    # ------------------------------------------------------------------
    def get_available_sessions(
        self,
        year: int,
        meeting_key: int | None = None,
        *,
        as_of: datetime,
        refresh: bool = False,
    ) -> OpenF1Data[OpenF1Session]:
        """Sessions terminées à l'heure ``as_of`` (aucune future).

        Filtre serveur ``date_end<=as_of`` + recalage client
        (``date_end`` absent -> ligne abandonnée, conservateur).
        """
        eff_as_of = _require_aware(as_of)
        params: dict[str, str] = {
            "year": str(year),
            "date_end<=": eff_as_of.astimezone(UTC).isoformat(),
        }
        if meeting_key is not None:
            params["meeting_key"] = str(meeting_key)
        return cast(
            OpenF1Data[OpenF1Session],
            self._fetch(
                "sessions",
                params,
                as_of=eff_as_of,
                as_of_field="date_end",
                refresh=refresh,
                retrieval_year=year,
            ),
        )

    @staticmethod
    def classify_sessions(
        sessions: OpenF1Data[OpenF1Session], *, as_of: datetime
    ) -> dict[int, str]:
        """Session_key -> completed / in_progress / upcoming relativement à ``as_of``."""
        eff_as_of = _require_aware(as_of)
        classified: dict[int, str] = {}
        for record in sessions.records:
            start = record.date_start
            end = record.date_end
            # date_end absent : session démarrée dont la fin est inconnue →
            # on la considère encore en cours (prudence anti-futur).
            if end is not None and end <= eff_as_of:
                classified[record.session_key] = SESSION_STATUS_COMPLETED
            elif start <= eff_as_of:
                classified[record.session_key] = SESSION_STATUS_IN_PROGRESS
            else:
                classified[record.session_key] = SESSION_STATUS_UPCOMING
        return classified

    def get_session_results_safe(
        self, session_key: int, *, as_of: datetime
    ) -> OpenF1Data[OpenF1SessionResult]:
        """Résultats publiés sans jamais toucher aux données futures.

        Regarde d'abord la session : si elle ne s'est pas achevée (``date_end``
        > ``as_of``, ou ``date_start`` faute de fin connue), renvoie
        ``NOT_PUBLISHED`` sans appeler le endpoint résultat.
        """
        eff_as_of = _require_aware(as_of)
        sessions = self._fetch("sessions", {"session_key": str(session_key)})
        retrieved_at = sessions.retrieved_at
        if not sessions.records:
            sessions_avail = sessions.availability
            if sessions_avail in (
                DataAvailability.AUTH_REQUIRED,
                DataAvailability.UNAVAILABLE,
            ):
                return cast(
                    OpenF1Data[OpenF1SessionResult],
                    self._wrap(
                        endpoint="session_result",
                        params={"session_key": str(session_key)},
                        retrieved_at=retrieved_at,
                        availability=sessions_avail,
                        error=sessions.error,
                    ),
                )
            return cast(
                OpenF1Data[OpenF1SessionResult],
                self._wrap(
                    endpoint="session_result",
                    params={"session_key": str(session_key)},
                    retrieved_at=retrieved_at,
                    availability=DataAvailability.EMPTY,
                    error="session inconnue",
                ),
            )
        session = sessions.records[0]
        end = session.date_end or session.date_start
        if end > eff_as_of:
            self._logger.info(
                "openf1.fetch.not_published",
                session_key=session_key,
                as_of=eff_as_of.isoformat(),
                session_end=end.isoformat(),
            )
            return cast(
                OpenF1Data[OpenF1SessionResult],
                self._wrap(
                    endpoint="session_result",
                    params={"session_key": str(session_key)},
                    retrieved_at=retrieved_at,
                    availability=DataAvailability.NOT_PUBLISHED,
                    error="session non achevée à as_of",
                ),
            )
        # Le résultat peut être publié entre deux runs : le cache n'est pas
        # utilisé pour un état aussi volatile.
        return self.get_session_results(session_key, refresh=True)

    def get_starting_grid_safe(
        self, session_key: int, *, as_of: datetime
    ) -> OpenF1Data[OpenF1StartingGrid]:
        """Grille de départ sans jamais toucher aux données futures."""
        eff_as_of = _require_aware(as_of)
        sessions = self._fetch("sessions", {"session_key": str(session_key)})
        retrieved_at = sessions.retrieved_at
        if not sessions.records:
            avail = sessions.availability
            if avail in (
                DataAvailability.AUTH_REQUIRED,
                DataAvailability.UNAVAILABLE,
            ):
                return cast(
                    OpenF1Data[OpenF1StartingGrid],
                    self._wrap(
                        endpoint="starting_grid",
                        params={"session_key": str(session_key)},
                        retrieved_at=retrieved_at,
                        availability=avail,
                        error=sessions.error,
                    ),
                )
            return cast(
                OpenF1Data[OpenF1StartingGrid],
                self._wrap(
                    endpoint="starting_grid",
                    params={"session_key": str(session_key)},
                    retrieved_at=retrieved_at,
                    availability=DataAvailability.EMPTY,
                    error="session inconnue",
                ),
            )
        session = sessions.records[0]
        end = session.date_end or session.date_start
        if end > eff_as_of:
            self._logger.info(
                "openf1.fetch.not_published",
                session_key=session_key,
                as_of=eff_as_of.isoformat(),
                session_end=end.isoformat(),
            )
            return cast(
                OpenF1Data[OpenF1StartingGrid],
                self._wrap(
                    endpoint="starting_grid",
                    params={"session_key": str(session_key)},
                    retrieved_at=retrieved_at,
                    availability=DataAvailability.NOT_PUBLISHED,
                    error="session non achevée à as_of",
                ),
            )
        # Ici aussi : la publication peut arriver entre deux runs.
        return self.get_starting_grid(session_key, refresh=True)

    def find_meeting(
        self,
        year: int,
        *,
        grand_prix: str | None = None,
        country_name: str | None = None,
        circuit_short_name: str | None = None,
        refresh: bool = False,
    ) -> OpenF1Meeting | None:
        """Premier meeting correspondant (match insensible à la casse) ou None."""
        if not (grand_prix or country_name or circuit_short_name):
            raise ValueError("au moins un critère de recherche est requis")

        def _match(needle: str | None, haystack: str | None) -> bool:
            if needle is None:
                return True
            if haystack is None:
                return False
            return needle.strip().casefold() in haystack.strip().casefold()

        meetings = self.get_meetings(year, refresh=refresh)
        for record in meetings.records:
            if (
                (
                    _match(grand_prix, record.meeting_name)
                    or _match(grand_prix, record.meeting_official_name)
                )
                and _match(country_name, record.country_name)
                and _match(circuit_short_name, record.circuit_short_name)
            ):
                return record
        self._logger.info(
            "openf1.meeting.not_found",
            year=year,
            grand_prix=grand_prix,
            country_name=country_name,
            circuit_short_name=circuit_short_name,
        )
        return None
