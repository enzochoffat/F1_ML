"""DATA-004 — Tests unitaires des contrats OpenF1 (openf1_schemas)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from f1_predict.data.openf1_schemas import (
    DataAvailability,
    OpenF1Data,
    OpenF1Driver,
    OpenF1Interval,
    OpenF1Lap,
    OpenF1Meeting,
    OpenF1Pit,
    OpenF1Position,
    OpenF1RaceControl,
    OpenF1Session,
    OpenF1SessionResult,
    OpenF1StartingGrid,
    OpenF1Stint,
    OpenF1Weather,
    ensure_aware_datetime,
    parse_bool_like,
    parse_duration_like,
)

TS = "2023-09-16T13:59:07.606000+00:00"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def test_parse_duration_like_nombre_y_liste_et_str() -> None:
    assert parse_duration_like(91.743) == 91.743
    assert parse_duration_like(3) == 3.0
    assert parse_duration_like("+1 LAP") == "+1 LAP"
    assert parse_duration_like([77.565, 77.727, None]) == [
        77.565,
        77.727,
        None,
    ]
    assert parse_duration_like(None) is None


def test_parse_bool_like() -> None:
    assert parse_bool_like(True) is True
    assert parse_bool_like(0) is False
    assert parse_bool_like(1) is True
    assert parse_bool_like("false") is False
    assert parse_bool_like("true") is True
    assert parse_bool_like(None) is None


def test_ensure_aware_datetime_naif_attache_utc() -> None:
    naive = datetime(2024, 3, 1, 10, 0, 0)
    result = ensure_aware_datetime(naive)
    assert result.tzinfo is not None  # type: ignore[union-attr]
    assert result.utcoffset().total_seconds() == 0  # type: ignore[union-attr]


def test_data_availability_has_records() -> None:
    assert DataAvailability.AVAILABLE.has_records
    assert DataAvailability.PARTIAL.has_records
    assert not DataAvailability.EMPTY.has_records
    assert not DataAvailability.NOT_PUBLISHED.has_records
    assert DataAvailability.UNAVAILABLE.value == "UNAVAILABLE"


# ---------------------------------------------------------------------------
# Modèles endpoints
# ---------------------------------------------------------------------------
def test_meeting_valide_et_extras_conservees() -> None:
    meeting = OpenF1Meeting.model_validate(
        {
            "meeting_key": 1296,
            "year": 2026,
            "date_start": "2026-10-09T09:30:00+00:00",
            "date_end": "2026-10-11T14:00:00+00:00",
            "meeting_name": "Singapore Grand Prix",
            "circuit_short_name": "Singapore",
            "circuit_image": "https://media.example/singapore.png",
            "is_cancelled": 0,
        }
    )
    assert meeting.meeting_key == 1296
    assert meeting.date_start.year == 2026
    assert meeting.date_start.tzinfo is not None
    assert meeting.is_cancelled is False
    assert meeting.extra_fields().get("circuit_image") == "https://media.example/singapore.png"
    assert meeting.missing_fields() == (
        "circuit_key",
        "circuit_type",
        "country_code",
        "country_key",
        "country_name",
        "gmt_offset",
        "location",
        "meeting_official_name",
    )


def test_meeting_champs_stricts_manquants_rejete() -> None:
    with pytest.raises(ValidationError):
        OpenF1Meeting.model_validate({"year": 2026, "date_start": TS})


def test_session_valide_avec_dernier_champ_optionnel() -> None:
    session = OpenF1Session.model_validate(
        {
            "session_key": 9140,
            "meeting_key": 1216,
            "session_name": "Sprint Qualifying",
            "session_type": "Sprint Qualifying",
            "year": 2023,
            "date_start": TS,
            "is_cancelled": False,
        }
    )
    assert session.session_type == "Sprint Qualifying"
    assert session.date_end is None
    assert session.missing_fields() == (
        "circuit_key",
        "circuit_short_name",
        "country_code",
        "country_key",
        "country_name",
        "date_end",
        "gmt_offset",
        "location",
    )


def test_driver_valide_sans_clé() -> None:
    driver = OpenF1Driver.model_validate(
        {"driver_number": 1, "full_name": "Max VERSTAPPEN", "team_colour": "3671C6"}
    )
    assert driver.driver_number == 1
    assert driver.session_key is None
    assert driver.team_name is None


def test_lap_valide_segments_tableau_et_date() -> None:
    lap = OpenF1Lap.model_validate(
        {
            "driver_number": 63,
            "lap_number": 8,
            "session_key": 9161,
            "lap_duration": 91.743,
            "duration_sector_1": 26.966,
            "i1_speed": 307,
            "is_pit_out_lap": False,
            "date_start": TS,
            "segments_sector_1": [2049, 2049, 2051],
        }
    )
    assert lap.lap_duration == pytest.approx(91.743)
    assert lap.i1_speed == 307.0
    assert lap.segments_sector_1 == (2049, 2049, 2051)
    assert lap.date_start.tzinfo is not None  # type: ignore[union-attr]


def test_position_valide() -> None:
    row = OpenF1Position.model_validate(
        {"driver_number": 40, "position": 2, "date": TS, "session_key": 9144}
    )
    assert row.position == 2
    assert row.meeting_key is None


def test_interval_gap_to_leader_chaîne_plus_un_lap() -> None:
    row = OpenF1Interval.model_validate(
        {
            "driver_number": 1,
            "date": TS,
            "session_key": 9165,
            "interval": 0.003,
            "gap_to_leader": "+1 LAP",
        }
    )
    assert row.interval == pytest.approx(0.003)
    assert row.gap_to_leader == "+1 LAP"


def test_stint_valide() -> None:
    stint = OpenF1Stint.model_validate(
        {
            "driver_number": 16,
            "stint_number": 1,
            "session_key": 9165,
            "meeting_key": 1219,
            "compound": "SOFT",
            "lap_start": 1,
            "lap_end": 20,
            "tyre_age_at_start": 3,
        }
    )
    assert stint.compound == "SOFT"
    assert stint.lap_end == 20
    assert stint.stint_number == 1


def test_pit_sans_stop_duration_pre_2024() -> None:
    pit = OpenF1Pit.model_validate(
        {
            "driver_number": 16,
            "date": TS,
            "session_key": 9877,
            "lap_number": 31,
            "lane_duration": 22.215,
            "pit_duration": 22.215,
        }
    )
    assert pit.stop_duration is None
    assert pit.missing_fields() == ("meeting_key", "stop_duration")


def test_pit_fields_set_semantique() -> None:
    """Un champ fourni explicitement avec sa valeur n'est jamais 'manquant'."""
    explicit = OpenF1Pit.model_validate(
        {
            "driver_number": 81,
            "date": TS,
            "session_key": 9877,
            "meeting_key": 1272,
            "lap_number": 47,
            "lane_duration": 22.159,
            "pit_duration": 22.159,
            "stop_duration": 2.1,
        }
    )
    assert explicit.stop_duration == pytest.approx(2.1)
    assert explicit.missing_fields() == ()


def test_weather_rainfall_int() -> None:
    weather = OpenF1Weather.model_validate(
        {
            "date": TS,
            "air_temperature": 27.5,
            "pressure": 1009.0,
            "rainfall": 0,
            "wind_direction": 180,
            "wind_speed": 1.3,
        }
    )
    assert weather.rainfall is False
    assert weather.track_temperature is None
    assert weather.wind_direction == 180


def test_race_control_driver_number_null() -> None:
    rc = OpenF1RaceControl.model_validate(
        {
            "category": "SessionStatus",
            "date": TS,
            "message": "Session Started",
            "driver_number": None,
            "flag": None,
            "qualifying_phase": None,
            "scope": "Track",
            "sector": None,
        }
    )
    assert rc.driver_number is None
    assert rc.flag is None


def test_session_result_duration_liste_quali_et_dnf() -> None:
    quali = OpenF1SessionResult.model_validate(
        {
            "driver_number": 1,
            "position": 1,
            "session_key": 7782,
            "duration": [78.1, 77.5, 76.4],
            "gap_to_leader": [0.5, 0.2, 0.0],
            "number_of_laps": 3,
            "dnf": False,
            "dns": False,
            "dsq": False,
        }
    )
    assert quali.duration == [78.1, 77.5, 76.4]

    dnf_row = OpenF1SessionResult.model_validate(
        {
            "driver_number": 22,
            "position": 17,
            "duration": None,
            "gap_to_leader": "+1 LAP",
            "dnf": True,
        }
    )
    assert dnf_row.duration is None
    assert dnf_row.gap_to_leader == "+1 LAP"
    assert dnf_row.dnf is True


def test_session_result_rejette_driver_number_absent() -> None:
    with pytest.raises(ValidationError):
        OpenF1SessionResult.model_validate({"position": 1, "session_key": 7782})


def test_starting_grid_valide() -> None:
    row = OpenF1StartingGrid.model_validate(
        {
            "position": 1,
            "driver_number": 1,
            "lap_duration": 76.732,
            "session_key": 7783,
        }
    )
    assert row.position == 1
    assert row.lap_duration == pytest.approx(76.732)


# ---------------------------------------------------------------------------
# Enveloppe OpenF1Data
# ---------------------------------------------------------------------------
def test_openf1_data_roundtrip_et_log_dict() -> None:
    records = (
        OpenF1Lap(
            driver_number=63,
            lap_number=8,
            session_key=9161,
            lap_duration=91.743,
            date_start=datetime(2023, 9, 16, 13, 59, 7, tzinfo=UTC),
        ),
    )
    payload = OpenF1Data[OpenF1Lap](
        endpoint="laps",
        params={"session_key": "9161"},
        retrieved_at=datetime(2025, 1, 1, tzinfo=UTC),
        availability=DataAvailability.AVAILABLE,
        records=records,
        unknown_fields=("segments_sector_1",),
        driver_coverage=1.0,
    )
    assert payload.n_records == 1
    assert payload.records[0].driver_number == 63

    dumped = payload.model_dump()
    rebuilt = OpenF1Data[OpenF1Lap].model_validate(dumped)
    assert rebuilt.records[0].lap_duration == pytest.approx(91.743)
    assert rebuilt.availability is DataAvailability.AVAILABLE

    log_dict = payload.to_log_dict()
    assert log_dict["endpoint"] == "laps"
    assert log_dict["n_records"] == 1
    assert log_dict["availability"] == "AVAILABLE"
    assert log_dict["cached"] is False


def test_openf1_data_retrieved_at_naif() -> None:
    payload = OpenF1Data[OpenF1Driver](
        endpoint="drivers",
        params={},
        retrieved_at=datetime(2025, 1, 1),
        availability=DataAvailability.EMPTY,
    )
    assert payload.retrieved_at.tzinfo == UTC
