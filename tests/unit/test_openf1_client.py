"""DATA-004 — Tests du client OpenF1 (aucun réseau : demandes simulées).

Couvre les scénarios T01–T10 du ticket + tests anti-leakage, cache local,
pacing et secret non journalisé.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import requests

from f1_predict.config import get_settings, reset_logging
from f1_predict.config.logging import configure_logging, get_logger
from f1_predict.data.openf1_client import (
    SESSION_STATUS_COMPLETED,
    SESSION_STATUS_IN_PROGRESS,
    SESSION_STATUS_UPCOMING,
    OpenF1Client,
    RateLimiter,
)
from f1_predict.data.openf1_raw_store import JsonOpenF1RawStore
from f1_predict.data.openf1_schemas import DataAvailability


@pytest.fixture(autouse=True)
def _clean_slate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """Isole chaque test : pas de F1_* résiduel, CWD vide, cache/logging vidés."""
    for var in [v for v in os.environ if v.startswith("F1_")]:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    reset_logging()
    yield
    reset_logging()
    get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Infrastructure : horloge, session d'enregistrement, réponses simulées
# ---------------------------------------------------------------------------
BASE_TIME = datetime(2025, 1, 1, tzinfo=UTC)


class FakeClock:
    """Horloge controllable : le sleep fait avancer le temps (déterministe)."""

    def __init__(self) -> None:
        self._now = BASE_TIME
        self.sleeps: list[float] = []

    def now(self) -> datetime:
        return self._now

    def sleep(self, seconds: float) -> None:
        self._now = self._now + timedelta(seconds=seconds)
        self.sleeps.append(seconds)

    def advance(self, seconds: float) -> None:
        self._now = self._now + timedelta(seconds=seconds)


class ImmediateRateLimiter(RateLimiter):
    """Pacing désactivé pour les tests de retry (les sleeps ne sont que des backoffs)."""

    def acquire(self) -> None:
        return None


@dataclass
class _Call:
    url: str
    params: dict[str, str] | None
    timeout: float | None
    headers: dict[str, str] | None


class RecordingSession(requests.Session):
    """Session fictive : enregistre les appels pilotes via handler."""

    def __init__(self, handler: Callable[[_Call], Any]) -> None:
        super().__init__()
        self._handler = handler
        self.calls: list[_Call] = []

    def get(  # type: ignore[override]
        self,
        url: str,
        params: dict[str, str] | None = None,
        timeout: float | None = None,
        headers: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> requests.Response:
        call = _Call(url=url, params=params, timeout=timeout, headers=headers)
        self.calls.append(call)
        outcome = self._handler(call)
        if isinstance(outcome, Exception):
            raise outcome
        assert isinstance(outcome, requests.Response)
        return outcome


def _response(
    *,
    status: int = 200,
    payload: Any = None,
    headers: dict[str, str] | None = None,
    text: str | None = None,
) -> requests.Response:
    resp = requests.Response()
    resp.status_code = status
    resp.encoding = "utf-8"
    if text is not None:
        resp._content = text.encode("utf-8")
    elif payload is not None:
        resp._content = json.dumps(payload).encode("utf-8")
    else:
        resp._content = b""
    if headers:
        resp.headers.update(headers)
    return resp


def _sequence(*outcomes: Any) -> Callable[[_Call], Any]:
    """Handler par étapes : n-ième tentative -> n-ième résultat (répète le dernier)."""
    state = {"n": 0}

    def handler(_call: _Call) -> Any:
        index = state["n"]
        state["n"] += 1
        return outcomes[index] if index < len(outcomes) else outcomes[-1]

    return handler


def make_client(
    handler: Callable[[_Call], Any],
    *,
    max_retries: int = 3,
    backoff: float = 1.0,
    backoff_max: float = 30.0,
    max_records: int = 200_000,
    raw_store: JsonOpenF1RawStore | None = None,
    live_token: str | None = None,
    fake_clock: FakeClock | None = None,
) -> tuple[OpenF1Client, RecordingSession, FakeClock]:
    clock = fake_clock if fake_clock is not None else FakeClock()
    session = RecordingSession(handler)
    client = OpenF1Client(
        timeout_seconds=5.0,
        max_retries=max_retries,
        backoff_seconds=backoff,
        backoff_max_seconds=backoff_max,
        max_records=max_records,
        raw_store=raw_store,
        live_token=live_token,
        session=session,
        clock=clock.now,
        sleep_fn=clock.sleep,
        jitter_fn=lambda low, high: 0.0,
        rate_limiter=ImmediateRateLimiter(rps=1, rpm=1),
        logger=get_logger(__name__),
    )
    return client, session, clock


# ---------------------------------------------------------------------------
# Échantillons de réponses (issus de la doc openf1.org)
# ---------------------------------------------------------------------------
TS0 = "2023-09-16T13:59:07.606000+00:00"
AS_OF_UTC = datetime(2023, 9, 16, 14, 30, tzinfo=UTC)


def _lap_row(driver: int, lap: int, start_ts: str, duration: float) -> dict[str, Any]:
    return {
        "date_start": start_ts,
        "driver_number": driver,
        "lap_number": lap,
        "lap_duration": duration,
        "duration_sector_1": 26.966,
        "i1_speed": 307,
        "is_pit_out_lap": False,
        "session_key": 9161,
        "meeting_key": 1219,
    }


def _laps_payload() -> list[dict[str, Any]]:
    return [
        _lap_row(63, 8, TS0, 91.743),
        _lap_row(63, 9, "2023-09-16T14:00:39.888000+00:00", 92.282),
        _lap_row(44, 5, "2023-09-16T13:58:30.000000+00:00", 90.912),
        _lap_row(44, 6, "2023-09-16T14:35:00.000000+00:00", 91.500),
        _lap_row(1, 2, "2023-09-16T14:31:00.000000+00:00", 89.990),
    ]


def _session_row(
    key: int,
    start: str,
    end: str | None,
    *,
    name: str = "Race",
    meeting_key: int = 1219,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "session_key": key,
        "meeting_key": meeting_key,
        "session_name": name,
        "session_type": "Race" if name == "Race" else "Practice",
        "year": 2023,
        "date_start": start,
        "circuit_short_name": "Singapore",
        "country_name": "Singapore",
        "location": "Marina Bay",
        "is_cancelled": False,
    }
    if end is not None:
        row["date_end"] = end
    return row


def _sessions_payload() -> list[dict[str, Any]]:
    """as_of = 2023-09-16T14:30 : 9161 terminée, 9162 en cours, 9163 future."""
    return [
        _session_row(
            9161,
            "2023-09-15T09:30:00+00:00",
            "2023-09-15T10:00:00+00:00",
            name="Practice 1",
        ),
        _session_row(
            9162,
            "2023-09-16T14:00:00+00:00",
            "2023-09-16T15:00:00+00:00",
            name="Qualifying",
        ),
        _session_row(
            9163,
            "2023-09-17T13:00:00+00:00",
            "2023-09-17T15:00:00+00:00",
            name="Race",
        ),
        _session_row(9164, "2023-09-16T12:00:00+00:00", None, name="Practice 2"),
    ]


def _results_payload() -> list[dict[str, Any]]:
    return [
        {
            "dnf": False,
            "dns": False,
            "dsq": False,
            "driver_number": 1,
            "duration": 77.565,
            "gap_to_leader": 0,
            "number_of_laps": 24,
            "meeting_key": 1143,
            "position": 1,
            "session_key": 7782,
        },
        {
            "dnf": False,
            "dns": False,
            "dsq": False,
            "driver_number": 14,
            "duration": 77.727,
            "gap_to_leader": 0.162,
            "number_of_laps": 26,
            "meeting_key": 1143,
            "position": 2,
            "session_key": 7782,
        },
        {
            "dnf": True,
            "dns": False,
            "dsq": False,
            "driver_number": 31,
            "duration": None,
            "gap_to_leader": "+1 LAP",
            "number_of_laps": 23,
            "meeting_key": 1143,
            "position": 3,
            "session_key": 7782,
        },
    ]


def _grid_payload() -> list[dict[str, Any]]:
    return [
        {"position": 1, "driver_number": 1, "lap_duration": 76.732, "session_key": 7783},
        {"position": 2, "driver_number": 63, "lap_duration": 76.968, "session_key": 7783},
        {"position": 3, "driver_number": 44, "lap_duration": 77.104, "session_key": 7783},
    ]


def _weather_payload() -> list[dict[str, Any]]:
    return [
        {
            "date": TS0,
            "air_temperature": 27.5,
            "track_temperature": 38.0,
            "humidity": 60.5,
            "pressure": 1005.5,
            "rainfall": 0,
            "wind_direction": 150,
            "wind_speed": 2.2,
            "session_key": 9161,
            "meeting_key": 1219,
        }
    ]


def _race_control_payload() -> list[dict[str, Any]]:
    return [
        {
            "category": "Flag",
            "date": "2023-06-04T14:21:01+00:00",
            "driver_number": 1,
            "flag": "BLACK AND WHITE",
            "lap_number": 59,
            "meeting_key": 1211,
            "message": "BLACK AND WHITE FLAG FOR CAR 1 (VER) - TRACK LIMITS",
            "qualifying_phase": None,
            "scope": "Driver",
            "sector": None,
            "session_key": 9102,
        },
        {
            "category": "SessionStatus",
            "date": "2023-06-04T14:00:00+00:00",
            "driver_number": None,
            "flag": None,
            "lap_number": None,
            "meeting_key": 1211,
            "message": "Session Started",
            "qualifying_phase": None,
            "scope": "Track",
            "sector": None,
            "session_key": 9102,
        },
    ]


def _pit_payload() -> list[dict[str, Any]]:
    return [
        {
            "date": "2025-10-26T20:46:37.358000+00:00",
            "driver_number": 16,
            "lane_duration": 22.215,
            "lap_number": 31,
            "meeting_key": 1272,
            "pit_duration": 22.215,
            "session_key": 9877,
            "stop_duration": 2.2,
        },
        {
            "date": "2025-10-26T21:09:49.689000+00:00",
            "driver_number": 81,
            "lane_duration": 22.159,
            "lap_number": 47,
            "meeting_key": 1272,
            "pit_duration": 22.159,
            "session_key": 9877,
        },
    ]


def _stints_payload() -> list[dict[str, Any]]:
    return [
        {
            "compound": "SOFT",
            "driver_number": 16,
            "lap_end": 20,
            "lap_start": 1,
            "meeting_key": 1219,
            "session_key": 9165,
            "stint_number": 1,
            "tyre_age_at_start": 3,
        },
        {
            "compound": "MEDIUM",
            "driver_number": 20,
            "lap_end": 62,
            "lap_start": 44,
            "meeting_key": 1219,
            "session_key": 9165,
            "stint_number": 3,
            "tyre_age_at_start": 5,
        },
    ]


def _intervals_payload() -> list[dict[str, Any]]:
    return [
        {
            "date": "2023-09-17T13:31:02.395000+00:00",
            "driver_number": 1,
            "gap_to_leader": 41.019,
            "interval": 0.003,
            "meeting_key": 1219,
            "session_key": 9165,
        },
        {
            "date": "2023-09-17T13:32:02.395000+00:00",
            "driver_number": 14,
            "gap_to_leader": "+1 LAP",
            "interval": None,
            "meeting_key": 1219,
            "session_key": 9165,
        },
    ]


# ---------------------------------------------------------------------------
# T01 — Réponse HTTP valide
# ---------------------------------------------------------------------------
def test_t01_reponse_valide_decodée(tmp_path: Path) -> None:
    client, session, _clock = make_client(lambda _c: _response(payload=_laps_payload()))

    result = client.get_laps(9161)

    assert result.endpoint == "laps"
    assert result.params == {"session_key": "9161"}
    assert result.availability is DataAvailability.AVAILABLE
    assert result.n_records == 5
    assert result.cached is False
    first = result.records[0]
    assert first.driver_number == 63
    assert first.lap_number == 8
    assert first.lap_duration == pytest.approx(91.743)
    assert first.is_pit_out_lap is False
    assert first.date_start is not None and first.date_start.tzinfo is not None
    assert session.calls[0].url.endswith("/v1/laps")
    assert session.calls[0].timeout == 5.0


def test_t01_endpoints_p1_typés() -> None:
    """P1 : weather / race_control / pit / stints / intervals sont etiques."""
    cases: dict[str, tuple[Callable[[], list[dict[str, Any]]], int]] = {
        "get_weather": (_weather_payload, 9161),
        "get_race_control": (_race_control_payload, 9102),
        "get_pit_stops": (_pit_payload, 9877),
        "get_stints": (_stints_payload, 9165),
        "get_intervals": (_intervals_payload, 9165),
    }
    for method, (payload_fn, expected_key) in cases.items():
        client, _session, _clock = make_client(lambda _c, p=payload_fn: _response(payload=p()))
        result = getattr(client, method)(9161)
        assert result.availability is DataAvailability.AVAILABLE, method
        assert result.n_records > 0, method
        assert result.records[0].session_key == expected_key, method


def test_t01_results_et_grid_decodés() -> None:
    state = {"result": False}

    def handler(call: _Call) -> requests.Response:
        if state["result"] is True:
            return _response(payload=_grid_payload())
        state["result"] = True
        return _response(payload=_results_payload())

    client, session, _ = make_client(handler)
    results = client.get_session_results(7782)
    grid = client.get_starting_grid(7783)

    assert results.availability is DataAvailability.AVAILABLE
    assert results.records[2].dnf is True
    assert results.records[2].gap_to_leader == "+1 LAP"
    assert grid.records[0].position == 1
    assert [c.url for c in session.calls][-1].endswith("/v1/starting_grid")


# ---------------------------------------------------------------------------
# T02 — Réponse vide
# ---------------------------------------------------------------------------
def test_t02_réponse_vide_liste_retournée() -> None:
    client, _session, _clock = make_client(lambda _c: _response(payload=[]))

    result = client.get_laps(9161)

    assert result.availability is DataAvailability.EMPTY
    assert result.records == ()
    assert result.n_records == 0
    assert result.driver_coverage is None
    assert result.error is None


# ---------------------------------------------------------------------------
# T03 — Timeout : géré, journalisé, disponibility UNAVAILABLE
# ---------------------------------------------------------------------------
def test_t03_timeout_reprises_et_journalisation(capfd: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="DEBUG")
    handler = _sequence(requests.Timeout("connect timed out"))
    client, session, clock = make_client(handler, max_retries=2)

    result = client.get_laps(9161)

    assert result.availability is DataAvailability.UNAVAILABLE
    assert result.records == ()
    assert result.error is not None and "Timeout" in result.error
    assert len(session.calls) == 3
    assert clock.sleeps == [1.0, 2.0]

    parsed = _json_logs(capfd)
    retry_events = [e for e in parsed if e.get("event") == "openf1.request.retry"]
    assert len(retry_events) == 2
    assert all(e["reason"] == "network" for e in retry_events)


def test_t03_connection_error_même_traitement() -> None:
    handler = _sequence(requests.ConnectionError("connection refused"))
    client, session, _clock = make_client(handler, max_retries=1)

    result = client.get_laps(9161)

    assert result.availability is DataAvailability.UNAVAILABLE
    assert len(session.calls) == 2


# ---------------------------------------------------------------------------
# T04 — Erreur HTTP 500 : reprises selon la configuration
# ---------------------------------------------------------------------------
def test_t04_http_500_reprises_avec_backoff() -> None:
    handler = _sequence(_response(status=500, text="boom"))
    client, session, clock = make_client(handler, max_retries=3)

    result = client.get_laps(9161)

    assert result.availability is DataAvailability.UNAVAILABLE
    assert result.error is not None and "500" in result.error
    assert len(session.calls) == 4
    assert clock.sleeps == [1.0, 2.0, 4.0]


def test_t04_statuts_retriables_paramétrés() -> None:
    for status in (429, 500, 502, 503, 504):
        handler = _sequence(_response(status=status, text="err"))
        client, session, _clock = make_client(handler, max_retries=2)

        result = client.get_laps(9161)

        assert result.availability is DataAvailability.UNAVAILABLE
        assert len(session.calls) == 3, status


def test_t04_429_respecte_retry_after_header() -> None:
    header = {"Retry-After": "7"}
    handler = _sequence(
        _response(status=429, text="slow down", headers=header),
        _response(payload=_laps_payload()),
    )
    client, session, clock = make_client(handler, max_retries=2)

    result = client.get_laps(9161)

    assert result.availability is DataAvailability.AVAILABLE
    assert len(session.calls) == 2
    assert clock.sleeps == [7.0]


# ---------------------------------------------------------------------------
# T05 — Erreur HTTP 400/404 : aucune reprise inutile
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("status", [400, 404])
def test_t05_erreurs_permanentes_sans_reprise(status: int) -> None:
    handler = _sequence(_response(status=status, text=json.dumps({"detail": "nope"})))
    client, session, clock = make_client(handler)

    result = client.get_laps(9161)

    assert result.availability is DataAvailability.UNAVAILABLE
    assert result.error is not None and str(status) in result.error
    assert len(session.calls) == 1
    assert clock.sleeps == []
    assert result.records == ()


def test_t05_message_contient_endpoint_et_params() -> None:
    client, _session, _clock = make_client(lambda _c: _response(status=400, text="bad"))

    result = client.get_session_results(7782)

    assert result.error is not None
    assert "session_result" in result.error
    assert "session_key" in result.error and "7782" in result.error


# ---------------------------------------------------------------------------
# T06 — Données partielles traitées explicitement
# ---------------------------------------------------------------------------
def test_t06_couverture_pilotes_signale_partial() -> None:
    payload = [_lap_row(63, 8, TS0, 91.0), _lap_row(44, 5, "2023-09-16T13:58:30+00:00", 90.0)]
    client, _session, _clock = make_client(lambda _c: _response(payload=payload))

    result = client.get_laps(9161, expected_drivers=(63, 44, 1))

    assert result.availability is DataAvailability.PARTIAL
    assert result.driver_coverage == pytest.approx(2 / 3)


def test_t06_champ_absent_ni_cinq_ni_zero() -> None:
    """Un champ manquant reste None (jamais remplacé par 0) et est repéré."""
    row = _lap_row(63, 8, TS0, 0.0)  # valeur explicite
    row.pop("lap_duration")
    client, _session, _clock = make_client(lambda _c: _response(payload=[row]))

    result = client.get_laps(9161)

    assert result.availability is DataAvailability.AVAILABLE
    record = result.records[0]
    assert record.lap_duration is None
    assert "lap_duration" in record.missing_fields()


def test_t06_ligne_invalide_sautée_sans_crash() -> None:
    payload = _laps_payload()
    del payload[0]["driver_number"]  # champ strict
    client, _session, _clock = make_client(lambda _c: _response(payload=payload))

    result = client.get_laps(9161)

    assert result.availability is DataAvailability.AVAILABLE
    assert result.skipped_rows == 1
    assert result.n_records == 4
    assert all(r.driver_number is not None for r in result.records)


def test_t06_champs_inconnus_rapportés() -> None:
    row = _lap_row(63, 8, TS0, 91.0)
    row["surprise_field"] = 42
    client, _session, _clock = make_client(lambda _c: _response(payload=[row]))

    result = client.get_laps(9161)

    assert result.unknown_fields == ("surprise_field",)
    assert result.records[0].extra_fields().get("surprise_field") == 42


# ---------------------------------------------------------------------------
# T07 — Paramètres de session correctement transmis
# ---------------------------------------------------------------------------
def test_t07_paramètres_transmis_avec_as_of() -> None:
    client, session, _clock = make_client(lambda _c: _response(payload=[]))

    client.get_laps(9161, driver_number=44, as_of=AS_OF_UTC)

    assert len(session.calls) == 1
    call = session.calls[0]
    assert call.url == "https://api.openf1.org/v1/laps"
    assert call.params == {
        "session_key": "9161",
        "driver_number": "44",
        "date_start<=": "2023-09-16T14:30:00+00:00",
    }


def test_t07_filtering_leakage_deux_couches() -> None:
    """Serveur (mock) renvoie tout ; le client retire les tours > as_of."""
    client, session, _clock = make_client(lambda _c: _response(payload=_laps_payload()))

    result = client.get_laps(9161, as_of=AS_OF_UTC)

    assert len(session.calls) == 1
    assert session.calls[0].params is not None
    assert "date_start<=" in session.calls[0].params
    assert result.n_records == 3
    for record in result.records:
        assert record.date_start is not None
        assert record.date_start <= AS_OF_UTC


def test_t07_as_of_naïf_rejeté_avant_requête() -> None:
    client, session, _clock = make_client(lambda _c: _response(payload=_laps_payload()))

    with pytest.raises(ValueError, match="timezone-aware"):
        client.get_laps(9161, as_of=datetime(2023, 9, 16, 14, 30))

    assert session.calls == []


# ---------------------------------------------------------------------------
# T08 — Cache local
# ---------------------------------------------------------------------------
def test_t08_cache_local_réutilisé_puis_rechargé(tmp_path: Path) -> None:
    clock = FakeClock()
    store = _store(tmp_path, expire=24.0, clock=clock)
    client1, session1, _clock = make_client(
        lambda _c: _response(payload=_laps_payload()), raw_store=store, fake_clock=clock
    )
    client2, session2, _clock2 = make_client(
        lambda _c: _response(payload=_laps_payload()), raw_store=store, fake_clock=clock
    )

    first = client1.get_laps(9161)
    assert first.cached is False
    assert len(session1.calls) == 1

    second = client2.get_laps(9161)
    assert second.cached is True
    assert second.availability is DataAvailability.AVAILABLE
    assert second.records == first.records
    assert second.retrieved_at == first.retrieved_at
    assert len(session2.calls) == 0

    refreshed = client2.get_laps(9161, refresh=True)
    assert refreshed.cached is False
    assert len(session2.calls) == 1


def test_t08_cache_expire_selon_politique(tmp_path: Path) -> None:
    clock = FakeClock()
    store = _store(tmp_path, expire=24.0, clock=clock)
    client1, session1, _clock = make_client(
        lambda _c: _response(payload=_laps_payload()), raw_store=store, fake_clock=clock
    )
    d1 = client1.get_laps(9161)
    assert d1.cached is False

    clock.advance(25 * 3600)  # le cache a dépassé son TTL
    client2, session2, _clock2 = make_client(
        lambda _c: _response(payload=_laps_payload()), raw_store=store, fake_clock=clock
    )
    d2 = client2.get_laps(9161)

    assert d2.cached is False
    assert len(session2.calls) == 1


def test_t08_meta_fichiers_complètes(tmp_path: Path) -> None:
    store = _store(tmp_path, expire=None)
    client, _session, _clock = make_client(
        lambda _c: _response(payload=_laps_payload()), raw_store=store
    )

    d1 = client.get_laps(9161)

    meta_files = sorted((tmp_path / "openf1").glob("*/*/*.meta.json"))
    payload_files = sorted((tmp_path / "openf1").glob("*/*/*.json"))
    payload_files = [p for p in payload_files if not p.name.endswith(".meta.json")]
    assert len(meta_files) == 1
    assert len(payload_files) == 1
    meta = json.loads(meta_files[0].read_text(encoding="utf-8"))
    assert meta["source"] == "openf1"
    assert meta["endpoint"] == "laps"
    assert meta["session_key"] == "9161"
    assert meta["n_records"] == d1.n_records
    assert meta["availability"] == "AVAILABLE"
    assert "retrieved_at" in meta
    d2 = store.load("laps", {"session_key": "9161"}, session_key="9161")
    assert d2 is not None and len(d2.payload) == 5


def _store(
    root: Path, *, expire: float | None, clock: FakeClock | None = None
) -> JsonOpenF1RawStore:
    shared = clock if clock is not None else FakeClock()
    return JsonOpenF1RawStore(root / "openf1", cache_max_age_hours=expire, clock=shared.now)


# ---------------------------------------------------------------------------
# T09 — Authentification requise : indisponibilité claire, pipeline robuste
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("status", [401, 403])
def test_t09_auth_required_sans_crash(status: int) -> None:
    handler = _sequence(_response(status=status, text="unauthorized"))
    client, session, _clock = make_client(handler, live_token="tok-env-1")

    result = client.get_laps(9161)

    assert result.availability is DataAvailability.AUTH_REQUIRED
    assert result.records == ()
    assert result.error is not None
    assert len(session.calls) == 1  # aucuna reprise sur auth
    assert result.records == ()


def test_t09_secret_jamais_journalisé(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="DEBUG")
    token = "tok-openf1-999secret"
    handler = _sequence(_response(status=403, text="forbidden"))
    client, session, _clock = make_client(handler, live_token=token)

    result = client.get_weather(9161)

    assert result.availability is DataAvailability.AUTH_REQUIRED
    assert session.calls[0].headers is not None
    assert session.calls[0].headers["Authorization"] == f"Bearer {token}"

    output = capfd.readouterr().out
    assert token not in output
    auth_events = [
        event for event in _json_events_from(output) if event.get("event") == "openf1.auth.required"
    ]
    assert len(auth_events) == 1


def test_t09_sans_jeton_pas_de_header_auth() -> None:
    client, session, _clock = make_client(lambda _c: _response(payload=_weather_payload()))

    client.get_weather(9161)

    assert session.calls[0].headers is None


# ---------------------------------------------------------------------------
# T10 — Gros volumes / forme inattendue : aucune perte silencieuse
# ---------------------------------------------------------------------------
def test_t10_volume_dépasse_garde_fou() -> None:
    client, _session, _clock = make_client(
        lambda _c: _response(payload=_laps_payload()), max_records=2
    )

    result = client.get_laps(9161)

    assert result.availability is DataAvailability.UNAVAILABLE
    assert result.records == ()
    assert result.error is not None and "max_records" in result.error


def test_t10_payload_non_liste_rejeté() -> None:
    client, _session, _clock = make_client(
        lambda _c: _response(payload={"detail": "Invalid query"})
    )

    result = client.get_laps(9161)

    assert result.availability is DataAvailability.UNAVAILABLE
    assert result.records == ()
    assert result.error is not None and "dict" in result.error


# ---------------------------------------------------------------------------
# Sessions disponibles / classification / *_safe (anti-leak)
# ---------------------------------------------------------------------------
def test_get_available_sessions_filter_par_date_end() -> None:
    client, session, _clock = make_client(lambda _c: _response(payload=_sessions_payload()))

    result = client.get_available_sessions(2023, as_of=AS_OF_UTC)

    assert session.calls[0].params is not None
    assert "date_end<=" in session.calls[0].params
    assert result.n_records == 1  # seulement 9161 ; 9164 sans date_end abandonné
    assert result.records[0].session_key == 9161


def test_classify_sessions_statuts() -> None:
    client, _session, _clock = make_client(lambda _c: _response(payload=_sessions_payload()))
    sessions_data = client.get_sessions(2023)

    classified = client.classify_sessions(sessions_data, as_of=AS_OF_UTC)

    assert classified == {
        9161: SESSION_STATUS_COMPLETED,
        9162: SESSION_STATUS_IN_PROGRESS,
        9163: SESSION_STATUS_UPCOMING,
        9164: SESSION_STATUS_IN_PROGRESS,
    }


def test_get_sessions_as_of_filter() -> None:
    client, session, _clock = make_client(lambda _c: _response(payload=_sessions_payload()))

    result = client.get_sessions(2023, as_of=AS_OF_UTC)

    assert session.calls[0].params is not None
    assert "date_start<=" in session.calls[0].params
    keys = {r.session_key for r in result.records}
    assert keys == {9161, 9162, 9164}


def test_results_safe_non_publié_nappelle_pas_resultat() -> None:
    payload = [_session_row(9163, "2023-09-17T13:00:00+00:00", "2023-09-17T15:00:00+00:00")]
    client, session, _clock = make_client(lambda _c: _response(payload=payload))

    result = client.get_session_results_safe(9163, as_of=AS_OF_UTC)

    assert result.availability is DataAvailability.NOT_PUBLISHED
    assert result.records == ()
    assert len(session.calls) == 1
    assert session.calls[0].url.endswith("/v1/sessions")


def test_results_safe_publié_après_le_fetch_résultat() -> None:
    past = [_session_row(9161, "2023-09-15T09:30:00+00:00", "2023-09-15T10:00:00+00:00")]

    def handler(_call: _Call) -> requests.Response:
        if _call.url.endswith("/sessions"):
            return _response(payload=past)
        return _response(payload=_results_payload())

    client, session, _clock = make_client(handler)

    result = client.get_session_results_safe(9161, as_of=AS_OF_UTC)

    assert result.availability is DataAvailability.AVAILABLE
    assert result.n_records == 3
    assert session.calls[-1].url.endswith("/v1/session_result")


def test_grid_safe_même_logique() -> None:
    past = [_session_row(9161, "2023-09-15T09:30:00+00:00", "2023-09-15T10:00:00+00:00")]
    future = [_session_row(9163, "2023-09-17T13:00:00+00:00", "2023-09-17T15:00:00+00:00")]

    def handler(call: _Call) -> requests.Response:
        assert call.params is not None
        if call.url.endswith("/sessions"):
            key = call.params.get("session_key")
            return _response(payload=past if key == "9161" else future)
        return _response(payload=_grid_payload())

    client, session, _clock = make_client(handler)

    ok = client.get_starting_grid_safe(9161, as_of=AS_OF_UTC)
    blocked = client.get_starting_grid_safe(9163, as_of=AS_OF_UTC)

    assert ok.availability is DataAvailability.AVAILABLE
    assert ok.n_records == 3
    assert blocked.availability is DataAvailability.NOT_PUBLISHED
    assert blocked.records == ()


def test_find_meetings_match_insensible_casse() -> None:
    meetings = _meetings_payload()
    client, _session, _clock = make_client(lambda _c: _response(payload=meetings))

    found = client.find_meeting(2023, country_name="singapore")

    assert found is not None
    assert found.meeting_key == 1296
    assert client.find_meeting(2023, country_name="atlantis") is None


def test_find_meetings_sans_critère_rejeté() -> None:
    client, _session, _clock = make_client(lambda _c: _response(payload=[]))

    with pytest.raises(ValueError, match="critère"):
        client.find_meeting(2023)


# ---------------------------------------------------------------------------
# Rate limiter (pacing)
# ---------------------------------------------------------------------------
def test_rate_limiter_respecte_rps_et_fenêtre_rpm() -> None:
    clock = FakeClock()
    limiter = RateLimiter(rps=10, rpm=3, clock=clock.now, sleep_fn=clock.sleep)

    limiter.acquire()
    limiter.acquire()
    limiter.acquire()
    limiter.acquire()

    assert [round(s, 3) for s in clock.sleeps] == [0.1, 0.1, 59.801]


def test_rate_limiter_refuse_config_invalide() -> None:
    with pytest.raises(ValueError):
        RateLimiter(rps=0, rpm=10)
    with pytest.raises(ValueError):
        RateLimiter(rps=1, rpm=0)


# ---------------------------------------------------------------------------
# from_settings / construction
# ---------------------------------------------------------------------------
def test_from_settings_utilise_la_configuration(tmp_path: Path) -> None:
    from f1_predict.config.settings import DataSettings, Settings

    settings = Settings(
        data=DataSettings(
            openf1_timeout_seconds=11.0,
            openf1_max_retries=7,
            openf1_rate_limit_rps=1.0,
            openf1_rate_limit_rpm=5,
            openf1_store_enabled=False,
        )
    )

    client = OpenF1Client.from_settings(settings)

    assert client._timeout_seconds == 11.0
    assert client._max_retries == 7
    assert client._max_records == 200_000
    assert client._raw_store is None
    assert client.live_enabled is False


def test_from_settings_store_avec_raw_dir(tmp_path: Path) -> None:
    from f1_predict.config.settings import DataSettings, Settings

    settings = Settings(data=DataSettings(raw_dir=tmp_path / "raw", openf1_store_enabled=True))

    client = OpenF1Client.from_settings(settings)

    assert isinstance(client._raw_store, JsonOpenF1RawStore)


# ---------------------------------------------------------------------------
# Utils
# ---------------------------------------------------------------------------
def _meetings_payload() -> list[dict[str, Any]]:
    return [
        {
            "circuit_key": 61,
            "circuit_short_name": "Singapore",
            "country_code": "SGP",
            "country_key": 157,
            "country_name": "Singapore",
            "date_end": "2023-09-17T15:00:00+00:00",
            "date_start": "2023-09-15T09:30:00+00:00",
            "gmt_offset": "08:00:00",
            "is_cancelled": False,
            "location": "Marina Bay",
            "meeting_key": 1296,
            "meeting_name": "Singapore Grand Prix",
            "meeting_official_name": "FORMULA 1 SINGAPORE GRAND PRIX 2023",
            "year": 2023,
        },
        {
            "circuit_key": 7,
            "circuit_short_name": "Spa-Francorchamps",
            "country_name": "Belgium",
            "date_end": "2023-07-29T15:00:00+00:00",
            "date_start": "2023-07-28T08:00:00+00:00",
            "meeting_key": 1203,
            "meeting_name": "Belgian Grand Prix",
            "meeting_official_name": "FORMULA 1 BELGIAN GRAND PRIX 2023",
            "year": 2023,
        },
    ]


def _json_logs(capfd: pytest.CaptureFixture[str]) -> list[dict[str, Any]]:
    return _json_events_from(capfd.readouterr().out)


def _json_events_from(output: str) -> list[dict[str, Any]]:
    """Parse les événements structlog JSON présents sur stdout."""
    events: list[dict[str, Any]] = []
    for line in output.splitlines():
        line = line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


@pytest.mark.parametrize(
    "client_method, endpoint_suffix",
    [
        ("get_drivers", "drivers"),
        ("get_positions", "position"),
        ("get_intervals", "intervals"),
        ("get_stints", "stints"),
        ("get_pit_stops", "pit"),
        ("get_race_control", "race_control"),
        ("get_weather", "weather"),
    ],
)
def test_getters_sans_clé_appellent_bon_endpoint(client_method: str, endpoint_suffix: str) -> None:
    client, session, _clock = make_client(lambda _c: _response(payload=[]))

    getattr(client, client_method)(9161)

    assert session.calls[0].url.endswith(f"/v1/{endpoint_suffix}")
    assert session.calls[0].params == {"session_key": "9161"}
