"""DATA-003 — Tests du client FastF1 (aucun réseau : `fastf1` entièrement mocké)."""

from __future__ import annotations

import os
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from f1_predict.config import get_settings, reset_logging
from f1_predict.data import (
    SESSION_ALIASES,
    CacheError,
    DataValidationError,
    FastF1CalendarProvider,
    FastF1Client,
    FastF1DriverInfo,
    FastF1Error,
    FastF1Lap,
    FastF1SessionInfo,
    FastF1SessionResult,
    FastF1Telemetry,
    FastF1Weather,
    SessionNotAvailableError,
)
from f1_predict.data.fastf1_client import _normalize_session_name


@pytest.fixture(autouse=True)
def _clean_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """Isole chaque test : pas de F1_* résiduel, CWD vide, logging/settings vidés."""
    for var in [v for v in os.environ if v.startswith("F1_")]:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    reset_logging()
    yield
    reset_logging()
    get_settings.cache_clear()


@pytest.fixture
def ff() -> Iterator[MagicMock]:
    """Remplace le module `fastf1` vu par le client (pas d'accès réseau/disque)."""
    with patch("f1_predict.data.fastf1_client.fastf1") as mock:
        yield mock


def _make_client(
    tmp_path: Path,
    *,
    cache_enabled: bool = False,
    downsample: float = 1.0,
) -> FastF1Client:
    return FastF1Client(
        tmp_path / "cache",
        cache_enabled=cache_enabled,
        telemetry_downsample_hz=downsample,
    )


def _laps_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Driver": "1",
                "LapNumber": 1.0,
                "LapTime": pd.Timedelta(seconds=95.5),
                "Sector1Time": pd.Timedelta(seconds=30.1),
                "Sector2Time": pd.Timedelta(seconds=35.2),
                "Sector3Time": pd.Timedelta(seconds=30.2),
                "Compound": "SOFT",
                "TyreLife": 1.0,
                "FreshTyre": True,
                "PitOutTime": pd.Timestamp("2024-03-01 10:30:55+00:00"),
                "PitInTime": pd.NaT,
                "SpeedST": 320.5,
                "SpeedFL": 310.2,
                "Stint": 1.0,
                "TrackStatus": "1",
                "LapStartTime": pd.Timestamp("2024-03-01 10:31:00+00:00"),
                "LapStartDate": pd.Timestamp("2024-03-01 10:31:00+00:00"),
            },
            {
                "Driver": "44",
                "LapNumber": 1.0,
                "LapTime": pd.Timedelta(seconds=96.1),
                "Sector1Time": pd.Timedelta(seconds=30.4),
                "Sector2Time": pd.Timedelta(seconds=35.4),
                "Sector3Time": pd.Timedelta(seconds=30.3),
                "Compound": "MEDIUM",
                "TyreLife": 2.0,
                "FreshTyre": False,
                "PitOutTime": pd.NaT,
                "PitInTime": pd.NaT,
                "SpeedST": 318.0,
                "SpeedFL": 309.0,
                "Stint": 1.0,
                "TrackStatus": "1",
                "LapStartTime": pd.Timestamp("2024-03-01 10:31:02+00:00"),
                "LapStartDate": pd.Timestamp("2024-03-01 10:31:02+00:00"),
            },
        ]
    )


def _telemetry_df() -> pd.DataFrame:
    n = 12  # 12 échantillons @ 0.5 s => 5.5 s de données
    return pd.DataFrame(
        {
            "Time": pd.to_timedelta([i * 0.5 for i in range(n)], unit="s"),
            "LapNumber": [1.0] * n,
            "X": [float(i * 10) for i in range(n)],
            "Y": [float(i * 2) for i in range(n)],
            "Z": [0.0] * n,
            "Speed": [300.0 + i for i in range(n)],
            "Throttle": [float(50 + i) for i in range(n)],
            "Brake": [bool(i % 2 == 0) for i in range(n)],
            "nGear": [6 + (i % 2) for i in range(n)],
            "RPM": [12000.0 + i for i in range(n)],
            "DRS": [i % 2 for i in range(n)],
        }
    )


def _weather_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Time": pd.Timestamp("2024-03-01 10:30:00+00:00"),
                "AirTemp": 25.5,
                "TrackTemp": 35.2,
                "Humidity": 45.0,
                "WindSpeed": 3.2,
                "WindDirection": 180.0,
                "Pressure": 1013.0,
                "Rainfall": 0.0,
            },
            {
                "Time": pd.Timestamp("2024-03-01 10:31:00+00:00"),
                "AirTemp": 26.0,
                "TrackTemp": 36.0,
                "Humidity": 50.0,
                "WindSpeed": 4.0,
                "WindDirection": 190.0,
                "Pressure": 1012.0,
                "Rainfall": 1.0,
            },
        ]
    )


def _results_df() -> pd.DataFrame:
    return pd.DataFrame([{"Position": 1.0, "DriverNumber": 1, "Points": 25.0}])


class _FakeLaps:
    def __init__(
        self,
        df: pd.DataFrame,
        telemetry_map: dict[str, pd.DataFrame] | None,
        driver: str | None = None,
    ) -> None:
        self._df = df
        self._telemetry_map = telemetry_map
        self._driver = driver

    @property
    def empty(self) -> bool:
        return self._df.empty

    def iterlaps(self) -> Iterator[tuple[int, pd.Series]]:
        yield from self._df.iterrows()

    def pick_drivers(self, *drivers: str) -> _FakeLaps:
        sub = self._df[self._df["Driver"].isin(drivers)]
        selected = drivers[0] if self._telemetry_map and drivers[0] in self._telemetry_map else None
        return _FakeLaps(sub, self._telemetry_map, selected)

    def get_telemetry(self) -> pd.DataFrame:
        if self._driver is None:
            raise ValueError("Telemetry data not available for this selection")
        assert self._telemetry_map is not None
        return self._telemetry_map[self._driver]


class _FakeEvent:
    _available = ("Practice 1", "Practice 2", "Practice 3", "Qualifying", "Race")

    def __init__(self) -> None:
        self._values: dict[str, Any] = {
            "EventName": "Bahrain Grand Prix",
            "Country": "Bahrain",
            "Location": "Sakhir",
            "CircuitShortName": "Bahrain",
        }

    year = 2024
    round_number = 1

    def get(self, key: str, default: Any = None) -> Any:
        return self._values.get(key, default)

    def get_session_name(self, identifier: str | int) -> str:
        if identifier in self._available:
            return str(identifier)
        raise ValueError(f"Session type {identifier!r} does not exist for this event")


class _FakeSession:
    """Session factice : drivers identifiés par numéro (comme FastF1 réel)."""

    NUMBER_FOR_CODE = {"1": "VER", "44": "HAM", "16": "LEC"}

    def __init__(self, name: str = "Practice 1") -> None:
        self.event = _FakeEvent()
        self.name = name
        self.session_type = "Practice"
        self.date = datetime(2024, 3, 1, 10, 30, tzinfo=UTC)
        self.date_end = datetime(2024, 3, 1, 11, 30, tzinfo=UTC)
        self.gmt_offset = "+03:00"
        self.drivers = ["1", "44", "16"]
        self.laps = _FakeLaps(
            _laps_df(),
            {num: _telemetry_df() for num in self.drivers},
        )
        self.weather_data = _weather_df()
        self.results = _results_df()
        self._driver_profiles = {
            "1": {
                "BroadcastName": "VER",
                "FullName": "Max Verstappen",
                "TeamName": "Red Bull Racing",
                "TeamColour": "1E41FF",
                "HeadshotUrl": "https://example.com/ver.png",
                "CountryCode": "NED",
            },
            "44": {
                "BroadcastName": "HAM",
                "FullName": "Lewis Hamilton",
                "TeamName": "Mercedes",
                "TeamColour": "00D2BE",
                "HeadshotUrl": "https://example.com/ham.png",
                "CountryCode": "GBR",
            },
            "16": {
                "BroadcastName": "LEC",
                "FullName": "Charles Leclerc",
                "TeamName": "Ferrari",
                "TeamColour": "DC0000",
                "HeadshotUrl": "https://example.com/lec.png",
                "CountryCode": "MON",
            },
        }

    def get_driver(self, driver_num: str) -> dict[str, Any]:
        return self._driver_profiles[str(driver_num)]


def _install_session(ff: MagicMock, session: _FakeSession) -> None:
    ff.get_session.return_value = session
    session.load = MagicMock(return_value=None)  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# Init + cache
# ---------------------------------------------------------------------------
class TestClientInit:
    def test_defaults(self, tmp_path: Path) -> None:
        client = _make_client(tmp_path)
        assert client._cache_enabled is False
        assert client._downsample_hz == 1.0
        assert client._cache_initialized is False

    def test_downsample_clamped_to_min(self, tmp_path: Path) -> None:
        client = _make_client(tmp_path, downsample=0.01)
        assert client._downsample_hz == 0.1

    def test_custom_downsample(self, tmp_path: Path) -> None:
        client = _make_client(tmp_path, downsample=2.0)
        assert client._downsample_hz == 2.0

    def test_ensure_cache_enabled_creates_dir(self, ff: MagicMock, tmp_path: Path) -> None:
        client = FastF1Client(tmp_path / "cache", cache_enabled=True)
        client._ensure_cache()
        assert (tmp_path / "cache").is_dir()
        ff.Cache.configure.assert_called_once_with(cache_dir=str(tmp_path / "cache"))

    def test_ensure_cache_enabled_failure_raises(self, ff: MagicMock, tmp_path: Path) -> None:
        ff.Cache.configure.side_effect = OSError("disk full")
        client = FastF1Client(tmp_path / "cache", cache_enabled=True)
        with pytest.raises(CacheError, match="Failed to enable FastF1 cache"):
            client._ensure_cache()

    def test_ensure_cache_disabled_no_enable(self, ff: MagicMock, tmp_path: Path) -> None:
        client = _make_client(tmp_path)
        client._ensure_cache()
        ff.Cache.enable_cache.assert_not_called()
        ff.Cache.set_disabled.assert_called_once_with(True)

    def test_ensure_cache_idempotent(self, ff: MagicMock, tmp_path: Path) -> None:
        client = FastF1Client(tmp_path / "cache", cache_enabled=True)
        client._ensure_cache()
        client._ensure_cache()
        assert ff.Cache.configure.call_count == 1


# ---------------------------------------------------------------------------
# Alias de sessions
# ---------------------------------------------------------------------------
class TestSessionAliases:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("FP1", "Practice 1"),
            ("PRACTICE 1", "Practice 1"),
            ("practice-2", "Practice 2"),
            ("Q", "Qualifying"),
            ("QUALI", "Qualifying"),
            ("QUALIFYING", "Qualifying"),
            ("R", "Race"),
            ("RACE", "Race"),
            ("SQ", "Sprint Qualifying"),
            ("SPRINT_QUALI", "Sprint Qualifying"),
            ("S", "Sprint"),
            ("SPRINT", "Sprint"),
        ],
    )
    def test_normalize(self, raw: str, expected: str) -> None:
        assert _normalize_session_name(raw) == expected

    def test_unknown_passthrough(self) -> None:
        assert _normalize_session_name("Sprint Shootout") == "Sprint Shootout"

    def test_aliases_complete(self) -> None:
        assert SESSION_ALIASES["Q"] == "Qualifying"
        assert len(SESSION_ALIASES) >= 15


# ---------------------------------------------------------------------------
# get_session
# ---------------------------------------------------------------------------
class TestGetSession:
    def test_full_session_result(self, ff: MagicMock, tmp_path: Path) -> None:
        session = _FakeSession("Qualifying")
        session.name = "Qualifying"
        session.session_type = "Qualifying"
        _install_session(ff, session)
        client = _make_client(tmp_path)

        result = client.get_session(2024, 1, "Q")

        ff.get_session.assert_called_once_with(2024, 1, "Qualifying")
        session.load.assert_called_once_with(
            laps=True, telemetry=True, weather=True, messages=False
        )
        assert isinstance(result, FastF1SessionResult)
        assert result.race_id == "2024-01"
        assert result.session_info.season == 2024
        assert result.session_info.round == 1
        assert result.session_info.session_name == "Qualifying"
        assert result.session_info.date_start.tzinfo is not None
        assert result.session_info.date_end is not None
        assert result.session_info.gmt_offset == "+03:00"
        assert result.session_info.circuit_short_name == "Bahrain"
        assert result.session_info.country == "Bahrain"

    def test_laps_parsed(self, ff: MagicMock, tmp_path: Path) -> None:
        _install_session(ff, _FakeSession())
        client = _make_client(tmp_path)
        result = client.get_session(2024, 1, "FP1", load_telemetry=False, load_weather=False)

        assert len(result.laps) == 2
        ver = result.laps[0]
        assert isinstance(ver, FastF1Lap)
        assert ver.driver == "1"
        assert ver.lap_number == 1
        assert ver.lap_time == pytest.approx(95.5)
        assert ver.sector_1_time == pytest.approx(30.1)
        assert ver.sector_2_time == pytest.approx(35.2)
        assert ver.sector_3_time == pytest.approx(30.2)
        assert ver.compound == "SOFT"
        assert ver.tyre_life == 1
        assert ver.fresh_tyre is True
        assert ver.is_pit_out is True  # PitOutTime renseigné
        assert ver.is_pit_in is False  # PitInTime NaT
        assert ver.speed_trap == pytest.approx(320.5)
        assert ver.speed_fl == pytest.approx(310.2)
        assert ver.stint == 1
        assert ver.track_status == "1"
        assert ver.lap_start_time is not None
        assert ver.lap_start_time.tzinfo is not None
        ham = result.laps[1]
        assert ham.is_pit_out is False
        assert ham.compound == "MEDIUM"

    def test_telemetry_downsampled_to_1hz(self, ff: MagicMock, tmp_path: Path) -> None:
        _install_session(ff, _FakeSession())
        client = _make_client(tmp_path, downsample=1.0)
        result = client.get_session(2024, 1, "FP1", load_laps=False, load_weather=False)

        ver_tel = [t for t in result.telemetry if t.driver == "1"]
        # 12 échantillons à 0.5 s (5.5 s) -> 6 points à 1 Hz
        assert len(ver_tel) == 6
        first = ver_tel[0]
        assert isinstance(first, FastF1Telemetry)
        assert first.lap_number == 1
        assert first.speed == pytest.approx(300.0)
        assert first.brake == pytest.approx(1.0)  # True -> numeric
        assert first.gear == 6
        assert first.rpm == pytest.approx(12000.0)
        assert first.drs == 0
        assert first.time == datetime(1970, 1, 1, 0, 0, 0, tzinfo=UTC)
        second = ver_tel[1]
        assert second.time == datetime(1970, 1, 1, 0, 0, 1, tzinfo=UTC)
        assert second.speed == pytest.approx(302.0)  # interpolation 300.5/301.5

    def test_telemetry_downsample_custom_hz(self, ff: MagicMock, tmp_path: Path) -> None:
        _install_session(ff, _FakeSession())
        client = _make_client(tmp_path, downsample=0.5)
        result = client.get_session(2024, 1, "FP1", load_laps=False, load_weather=False)

        ver_tel = [t for t in result.telemetry if t.driver == "1"]
        # 5.5 s @ 0.5 Hz -> points toutes les 2 s : 0,2,4 s
        assert len(ver_tel) == 3

    def test_weather_parsed(self, ff: MagicMock, tmp_path: Path) -> None:
        _install_session(ff, _FakeSession())
        client = _make_client(tmp_path)
        result = client.get_session(2024, 1, "FP1", load_laps=False, load_telemetry=False)

        assert len(result.weather) == 2
        w0, w1 = result.weather
        assert isinstance(w0, FastF1Weather)
        assert w0.time.tzinfo is not None
        assert w0.air_temp == pytest.approx(25.5)
        assert w0.track_temp == pytest.approx(35.2)
        assert w0.humidity == pytest.approx(45.0)
        assert w0.wind_speed == pytest.approx(3.2)
        assert w0.wind_direction == pytest.approx(180.0)
        assert w0.pressure == pytest.approx(1013.0)
        assert w0.rain is False
        assert w1.rain is True  # Rainfall 1.0

    def test_drivers_parsed(self, ff: MagicMock, tmp_path: Path) -> None:
        _install_session(ff, _FakeSession())
        client = _make_client(tmp_path)
        result = client.get_session(2024, 1, "FP1")

        assert len(result.drivers) == 3
        ver = result.drivers[0]
        assert isinstance(ver, FastF1DriverInfo)
        assert ver.driver_number == 1
        assert ver.broadcast_name == "VER"
        assert ver.full_name == "Max Verstappen"
        assert ver.team_name == "Red Bull Racing"
        assert ver.team_color == "1E41FF"
        assert ver.country_code == "NED"

    def test_results_serialized(self, ff: MagicMock, tmp_path: Path) -> None:
        _install_session(ff, _FakeSession())
        client = _make_client(tmp_path)
        result = client.get_session(2024, 1, "FP1")

        assert result.results_df == [{"Position": 1.0, "DriverNumber": 1, "Points": 25.0}]

    def test_load_flags_forwarded(self, ff: MagicMock, tmp_path: Path) -> None:
        session = _FakeSession()
        _install_session(ff, session)
        client = _make_client(tmp_path)
        result = client.get_session(
            2024, 1, "FP1", load_laps=False, load_telemetry=False, load_weather=False
        )
        session.load.assert_called_once_with(
            laps=False, telemetry=False, weather=False, messages=False
        )
        assert result.laps == ()
        assert result.telemetry == ()
        assert result.weather == ()

    def test_load_failure_wrapped(self, ff: MagicMock, tmp_path: Path) -> None:
        ff.get_session.side_effect = ValueError("Unknown session")
        client = _make_client(tmp_path)
        with pytest.raises(SessionNotAvailableError, match="2024-1-Practice 1"):
            client.get_session(2024, 1, "FP1")
        with pytest.raises(FastF1Error):
            client.get_session(2024, 1, "FP1")


# ---------------------------------------------------------------------------
# Sessions disponibles
# ---------------------------------------------------------------------------
class TestAvailableSessions:
    def test_conventional_event(self, ff: MagicMock, tmp_path: Path) -> None:
        ff.get_event.return_value = _FakeEvent()
        client = _make_client(tmp_path)
        sessions = client.get_available_sessions(2024, 1)
        assert sessions == ("Practice 1", "Practice 2", "Practice 3", "Qualifying", "Race")
        ff.get_event.assert_called_once_with(2024, 1)

    def test_get_event_failure_wrapped(self, ff: MagicMock, tmp_path: Path) -> None:
        ff.get_event.side_effect = OSError("network down")
        client = _make_client(tmp_path)
        with pytest.raises(FastF1Error, match="2024-1"):
            client.get_available_sessions(2024, 1)


# ---------------------------------------------------------------------------
# Modèles Pydantic
# ---------------------------------------------------------------------------
class TestModels:
    def test_exception_hierarchy(self) -> None:
        assert issubclass(SessionNotAvailableError, FastF1Error)
        assert issubclass(CacheError, FastF1Error)
        assert issubclass(DataValidationError, FastF1Error)
        assert issubclass(FastF1Error, Exception)

    def test_session_info_naive_datetime_gets_utc(self) -> None:
        info = FastF1SessionInfo(
            season=2024,
            round=1,
            session_name="Practice 1",
            session_type="Practice",
            date_start=datetime(2024, 3, 1, 10, 30),
        )
        assert info.date_start.tzinfo is not None
        assert info.date_start.utcoffset() == timedelta(0)

    def test_session_info_iso_string(self) -> None:
        info = FastF1SessionInfo(
            season=2024,
            round=1,
            session_name="Practice 1",
            session_type="Practice",
            date_start="2024-03-01T10:30:00Z",
        )
        assert info.date_start == datetime(2024, 3, 1, 10, 30, tzinfo=UTC)

    def test_session_info_rejects_bad_season(self) -> None:
        with pytest.raises(Exception):  # noqa: B017
            FastF1SessionInfo(
                season=1949,
                round=1,
                session_name="Practice 1",
                session_type="Practice",
                date_start=datetime(1949, 1, 1, tzinfo=UTC),
            )

    def test_lap_frozen_and_forbid_extra(self) -> None:
        lap = FastF1Lap(driver="VER", lap_number=1)
        with pytest.raises(Exception):  # noqa: B017
            lap.driver = "HAM"  # type: ignore[misc]
        with pytest.raises(Exception):  # noqa: B017
            FastF1Lap(driver="VER", lap_number=1, unknown_field=3)  # type: ignore[call-arg]

    def test_telemetry_epoch_seconds(self) -> None:
        point = FastF1Telemetry(driver="VER", lap_number=1, time=90.0)
        assert point.time == datetime(1970, 1, 1, 0, 1, 30, tzinfo=UTC)

    def test_telemetry_rejects_invalid_time(self) -> None:
        with pytest.raises(ValueError, match="Invalid time value"):
            FastF1Telemetry(driver="VER", lap_number=1, time="not-a-date")  # type: ignore[arg-type]

    def test_weather_defaults(self) -> None:
        w = FastF1Weather(time=datetime.now(UTC))
        assert w.rain is False
        assert w.air_temp is None

    def test_session_result_race_id_pads_round(self) -> None:
        info = FastF1SessionInfo(
            season=2024,
            round=5,
            session_name="Race",
            session_type="Race",
            date_start=datetime(2024, 5, 5, tzinfo=UTC),
        )
        result = FastF1SessionResult(session_info=info)
        assert result.race_id == "2024-05"


# ---------------------------------------------------------------------------
# Calendrier via provider
# ---------------------------------------------------------------------------
def _schedule_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "RoundNumber": 1,
                "EventName": "Bahrain Grand Prix",
                "Country": "Bahrain",
                "Location": "Sakhir",
                "EventFormat": "conventional",
                "Session1Date": pd.Timestamp("2024-02-29 14:30:00+03:00"),
                "Session5Date": pd.Timestamp("2024-03-02 18:00:00+03:00"),
            },
            {
                "RoundNumber": 2,
                "EventName": "Unknown Dates Grand Prix",
                "Country": "Nowhere",
                "Location": "Somewhere",
                "EventFormat": "conventional",
                "Session1Date": pd.NaT,
                "Session5Date": pd.NaT,
            },
            {
                "RoundNumber": 4,
                "EventName": "Chinese Grand Prix",
                "Country": "China",
                "Location": "Shanghai",
                "EventFormat": "sprint_qualifying",
                "Session1Date": pd.Timestamp("2024-04-19 13:30:00+08:00"),
                "Session5Date": pd.Timestamp("2024-04-21 15:00:00+08:00"),
            },
        ]
    )


class TestFastF1CalendarProvider:
    def test_delegates_to_injected_client(self) -> None:
        sentinel = (object(),)  # tuple immuable placeholder

        class _FakeClient:
            def __init__(self) -> None:
                self.calls: list[int] = []

            def fetch_season_calendar(self, season: int) -> tuple[Any, ...]:
                self.calls.append(season)
                return sentinel

        fake = _FakeClient()
        provider = FastF1CalendarProvider(client=fake)  # type: ignore[arg-type]
        assert provider.fetch_season(2024) == sentinel  # type: ignore[comparison-overlap]
        assert fake.calls == [2024]

    def test_fetch_season_mapping(self, ff: MagicMock, tmp_path: Path) -> None:
        ff.get_event_schedule.return_value = _schedule_df()
        provider = FastF1CalendarProvider(cache_dir=tmp_path / "cache", cache_enabled=False)

        events = provider.fetch_season(2024)

        ff.get_event_schedule.assert_called_once_with(2024, include_testing=False)
        # Round 2 (dates NaT) est ignoré avec warning
        assert [e.round for e in events] == [1, 4]
        bahrain, china = events
        assert bahrain.grand_prix == "Bahrain Grand Prix"
        assert bahrain.country == "Bahrain"
        assert bahrain.circuit == "Sakhir"
        assert bahrain.has_sprint is False
        assert bahrain.event_format == "conventional"
        # Session1Date local +03:00 ->tz UTC
        assert bahrain.start == datetime(2024, 2, 29, 11, 30, tzinfo=UTC)
        assert bahrain.end == datetime(2024, 3, 2, 15, 0, tzinfo=UTC)
        assert china.has_sprint is True
        assert china.event_format == "sprint_qualifying"
        assert china.start == datetime(2024, 4, 19, 5, 30, tzinfo=UTC)

    def test_fetch_season_sorted(self, ff: MagicMock, tmp_path: Path) -> None:
        df = _schedule_df()
        ff.get_event_schedule.return_value = df.iloc[::-1]  # ordre inverse
        provider = FastF1CalendarProvider(cache_dir=tmp_path / "cache", cache_enabled=False)
        events = provider.fetch_season(2024)
        assert [e.round for e in events] == sorted(e.round for e in events)

    def test_fetch_season_empty_raises(self, ff: MagicMock, tmp_path: Path) -> None:
        ff.get_event_schedule.return_value = pd.DataFrame(
            [
                {
                    "RoundNumber": 1,
                    "EventName": "X",
                    "Country": "Y",
                    "Location": "Z",
                    "EventFormat": "conventional",
                    "Session1Date": pd.NaT,
                    "Session5Date": pd.NaT,
                }
            ]
        )
        provider = FastF1CalendarProvider(cache_dir=tmp_path / "cache", cache_enabled=False)
        with pytest.raises(FastF1Error, match="No valid events"):
            provider.fetch_season(2024)

    def test_fetch_season_failure_wrapped(self, ff: MagicMock, tmp_path: Path) -> None:
        ff.get_event_schedule.side_effect = OSError("network down")
        provider = FastF1CalendarProvider(cache_dir=tmp_path / "cache", cache_enabled=False)
        with pytest.raises(FastF1Error, match="calendar"):
            provider.fetch_season(2024)

    def test_uses_settings_cache_by_default(self, ff: MagicMock, tmp_path: Path) -> None:
        ff.get_event_schedule.return_value = _schedule_df()
        provider = FastF1CalendarProvider()  # settings.data.cache_dir = .cache/fastf1
        provider.fetch_season(2024)
        ff.Cache.configure.assert_called_once()
        assert ff.Cache.configure.call_args.kwargs["cache_dir"].endswith("fastf1")
