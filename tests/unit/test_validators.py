"""DATA-007 — Tests unitaires pour les validateurs de données."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from f1_predict.data.openf1_schemas import (
    DataAvailability,
    OpenF1Data,
    OpenF1Driver,
    OpenF1Interval,
    OpenF1Lap,
    OpenF1Position,
    OpenF1RaceControl,
    OpenF1Session,
    OpenF1SessionResult,
    OpenF1StartingGrid,
    OpenF1Stint,
    OpenF1Weather,
)
from f1_predict.data.validation_report import (
    MissingValueStrategy,
    ValidationCategory,
    ValidationIssue,
    ValidationReport,
    ValidationSeverity,
)
from f1_predict.data.validators import (
    DEFAULT_CONFIG,
    ValidationConfig,
    validate_all,
    validate_driver_team_coherence,
    validate_duplicates,
    validate_missing_values,
    validate_schema,
    validate_session_coherence,
    validate_temporal_coherence,
    validate_types,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
TS = "2023-09-16T13:59:07.606000+00:00"
SESSION_KEY = 9165
MEETING_KEY = 1219


def make_session(name: str = "Race", session_key: int = SESSION_KEY) -> OpenF1Session:
    return OpenF1Session(
        session_key=session_key,
        meeting_key=MEETING_KEY,
        session_name=name,
        session_type=name,
        year=2023,
        date_start=datetime.fromisoformat(TS),
        date_end=datetime.fromisoformat(TS).replace(hour=15),
    )


def make_driver(number: int, name: str = "VER", team: str = "Red Bull") -> OpenF1Driver:
    return OpenF1Driver(
        driver_number=number,
        session_key=SESSION_KEY,
        meeting_key=MEETING_KEY,
        broadcast_name=name,
        full_name=f"Max {name}",
        team_name=team,
        team_colour="3671C6",
    )


def make_lap(
    driver: int = 1,
    lap_num: int = 1,
    lap_time: float = 90.5,
    sector_1: float = 28.0,
    sector_2: float = 30.0,
    sector_3: float = 32.5,
    session_key: int = SESSION_KEY,
) -> OpenF1Lap:
    return OpenF1Lap(
        driver_number=driver,
        lap_number=lap_num,
        session_key=session_key,
        meeting_key=MEETING_KEY,
        lap_duration=lap_time,
        duration_sector_1=sector_1,
        duration_sector_2=sector_2,
        duration_sector_3=sector_3,
        date_start=datetime.fromisoformat(TS),
    )


def make_position(driver: int = 1, pos: int = 1, session_key: int = SESSION_KEY) -> OpenF1Position:
    return OpenF1Position(
        driver_number=driver,
        position=pos,
        date=datetime.fromisoformat(TS),
        session_key=session_key,
        meeting_key=MEETING_KEY,
    )


def make_interval(
    driver: int = 1,
    interval: float = 0.5,
    gap: float = 1.2,
    session_key: int = SESSION_KEY,
) -> OpenF1Interval:
    return OpenF1Interval(
        driver_number=driver,
        date=datetime.fromisoformat(TS),
        interval=interval,
        gap_to_leader=gap,
        session_key=session_key,
        meeting_key=MEETING_KEY,
    )


def make_stint(
    driver: int = 1,
    stint_num: int = 1,
    compound: str = "SOFT",
    session_key: int = SESSION_KEY,
) -> OpenF1Stint:
    return OpenF1Stint(
        driver_number=driver,
        stint_number=stint_num,
        session_key=session_key,
        meeting_key=MEETING_KEY,
        compound=compound,
        lap_start=1,
        lap_end=20,
    )


def make_pit(
    driver: int = 1, lap: int = 10, duration: float = 22.5, session_key: int = SESSION_KEY
) -> OpenF1Pit:
    from f1_predict.data.openf1_schemas import OpenF1Pit

    return OpenF1Pit(
        driver_number=driver,
        date=datetime.fromisoformat(TS),
        session_key=session_key,
        meeting_key=MEETING_KEY,
        lap_number=lap,
        pit_duration=duration,
        lane_duration=duration,
    )


def make_weather(
    air_temp: float = 25.0,
    track_temp: float = 35.0,
    humidity: float = 60.0,
    session_key: int = SESSION_KEY,
) -> OpenF1Weather:
    return OpenF1Weather(
        date=datetime.fromisoformat(TS),
        session_key=session_key,
        meeting_key=MEETING_KEY,
        air_temperature=air_temp,
        track_temperature=track_temp,
        humidity=humidity,
        pressure=1010.0,
        wind_speed=5.0,
        wind_direction=180,
    )


def make_session_result(
    driver: int = 1,
    pos: int = 1,
    dnf: bool = False,
    session_key: int = SESSION_KEY,
) -> OpenF1SessionResult:
    return OpenF1SessionResult(
        driver_number=driver,
        position=pos,
        session_key=session_key,
        meeting_key=MEETING_KEY,
        dnf=dnf,
    )


def make_starting_grid(
    driver: int = 1, pos: int = 1, session_key: int = SESSION_KEY
) -> OpenF1StartingGrid:
    return OpenF1StartingGrid(
        driver_number=driver,
        position=pos,
        session_key=session_key,
        meeting_key=MEETING_KEY,
        lap_duration=90.0,
    )


def make_race_control(session_key: int = SESSION_KEY) -> OpenF1RaceControl:
    return OpenF1RaceControl(
        category="SessionStatus",
        date=datetime.fromisoformat(TS),
        message="Session Started",
        session_key=session_key,
        meeting_key=MEETING_KEY,
    )


def make_data(
    model: type[Any],
    records: list[Any],
    endpoint: str,
    availability: DataAvailability = DataAvailability.AVAILABLE,
) -> OpenF1Data[Any]:
    return OpenF1Data(
        endpoint=endpoint,
        params={},
        retrieved_at=datetime.now(UTC),
        availability=availability,
        records=tuple(records),
    )


def make_sessions_data(names: list[str]) -> OpenF1Data[OpenF1Session]:
    sessions = [make_session(name, SESSION_KEY + i) for i, name in enumerate(names)]
    return make_data(OpenF1Session, sessions, "sessions")


def make_drivers_data(numbers: list[int]) -> OpenF1Data[OpenF1Driver]:
    drivers = [make_driver(n) for n in numbers]
    return make_data(OpenF1Driver, drivers, "drivers")


# ---------------------------------------------------------------------------
# Tests for ValidationReport
# ---------------------------------------------------------------------------
class TestValidationReport:
    def test_empty_report(self) -> None:
        report = ValidationReport.empty("2026-18")
        assert report.race_id == "2026-18"
        assert report.issues == ()
        assert not report.has_errors
        assert not report.has_warnings

    def test_report_with_issues(self) -> None:
        issues = (
            ValidationIssue(
                category=ValidationCategory.MISSING,
                severity=ValidationSeverity.ERROR,
                endpoint="laps",
                session_name="Race",
                driver_number=1,
                message="Missing lap_duration",
            ),
            ValidationIssue(
                category=ValidationCategory.TEMPORAL,
                severity=ValidationSeverity.WARNING,
                endpoint="laps",
                session_name="Race",
                driver_number=1,
                message="Lap time too high",
            ),
        )
        report = ValidationReport(
            race_id="2026-18",
            generated_at=datetime.now(UTC),
            issues=issues,
        )
        assert report.has_errors
        assert report.has_warnings
        assert len(report.errors) == 1
        assert len(report.warnings) == 1
        assert len(report.issues_by_category(ValidationCategory.MISSING)) == 1
        assert len(report.issues_by_endpoint("laps")) == 2

    def test_to_log_dict(self) -> None:
        report = ValidationReport.empty("2026-18")
        log_dict = report.to_log_dict()
        assert log_dict["race_id"] == "2026-18"
        assert log_dict["total_issues"] == 0
        assert log_dict["n_errors"] == 0
        assert "categories" in log_dict
        assert "endpoints" in log_dict


# ---------------------------------------------------------------------------
# Tests for validate_schema
# ---------------------------------------------------------------------------
class TestValidateSchema:
    def test_no_issues_clean_data(self) -> None:
        sessions = make_sessions_data(["Race"])
        issues = validate_schema(sessions)
        assert len(issues) == 0

    def test_reports_skipped_rows(self) -> None:
        sessions = make_sessions_data(["Race"])
        sessions = OpenF1Data(
            endpoint="sessions",
            params={},
            retrieved_at=datetime.now(UTC),
            availability=DataAvailability.AVAILABLE,
            records=sessions.records,
            skipped_rows=3,
        )
        issues = validate_schema(sessions)
        assert len(issues) == 1
        assert issues[0].category == ValidationCategory.SCHEMA
        assert issues[0].severity == ValidationSeverity.WARNING
        assert "3 rows skipped" in issues[0].message

    def test_reports_unknown_fields(self) -> None:
        sessions = make_sessions_data(["Race"])
        sessions = OpenF1Data(
            endpoint="sessions",
            params={},
            retrieved_at=datetime.now(UTC),
            availability=DataAvailability.AVAILABLE,
            records=sessions.records,
            unknown_fields=("new_field", "another_field"),
        )
        issues = validate_schema(sessions)
        assert len(issues) == 1
        assert issues[0].severity == ValidationSeverity.INFO
        assert "new_field" in issues[0].message

    def test_reports_missing_declared_fields(self) -> None:
        from f1_predict.data.openf1_schemas import OpenF1Session

        # Missing required field session_key
        session = OpenF1Session.model_construct(
            meeting_key=MEETING_KEY,
            session_name="Race",
            year=2023,
            date_start=datetime.fromisoformat(TS),
        )
        sessions = make_data(OpenF1Session, [session], "sessions")
        issues = validate_schema(sessions)
        assert len(issues) == 1
        assert issues[0].severity == ValidationSeverity.WARNING
        assert "Missing required fields" in issues[0].message
        assert "session_key" in issues[0].message


# ---------------------------------------------------------------------------
# Tests for validate_types
# ---------------------------------------------------------------------------
class TestValidateTypes:
    def test_valid_lap_types(self) -> None:
        laps = make_data(OpenF1Lap, [make_lap()], "laps")
        issues = validate_types(laps)
        assert len(issues) == 0

    def test_invalid_lap_duration_type(self) -> None:
        # Use model_construct to bypass Pydantic validation
        lap = OpenF1Lap.model_construct(
            driver_number=1,
            lap_number=1,
            session_key=SESSION_KEY,
            meeting_key=MEETING_KEY,
            lap_duration="invalid",
            duration_sector_1=28.0,
            duration_sector_2=30.0,
            duration_sector_3=32.5,
            date_start=datetime.fromisoformat(TS),
        )
        laps = make_data(OpenF1Lap, [lap], "laps")
        issues = validate_types(laps)
        assert len(issues) == 1
        assert issues[0].category == ValidationCategory.TYPES
        assert issues[0].severity == ValidationSeverity.ERROR
        assert "lap_duration" in issues[0].message

    def test_invalid_sector_type(self) -> None:
        lap = OpenF1Lap.model_construct(
            driver_number=1,
            lap_number=1,
            session_key=SESSION_KEY,
            meeting_key=MEETING_KEY,
            lap_duration=90.0,
            duration_sector_1="invalid",
            duration_sector_2=30.0,
            duration_sector_3=32.5,
            date_start=datetime.fromisoformat(TS),
        )
        laps = make_data(OpenF1Lap, [lap], "laps")
        issues = validate_types(laps)
        assert len(issues) == 1
        assert issues[0].severity == ValidationSeverity.WARNING

    def test_invalid_position_type(self) -> None:
        pos = OpenF1Position.model_construct(
            driver_number=1,
            position="1",
            date=datetime.fromisoformat(TS),
            session_key=SESSION_KEY,
            meeting_key=MEETING_KEY,
        )
        positions = make_data(OpenF1Position, [pos], "position")
        issues = validate_types(positions)
        assert len(issues) == 1
        assert issues[0].severity == ValidationSeverity.ERROR

    def test_invalid_weather_type(self) -> None:
        weather = OpenF1Weather.model_construct(
            date=datetime.fromisoformat(TS),
            session_key=SESSION_KEY,
            meeting_key=MEETING_KEY,
            air_temperature="hot",
            track_temperature=35.0,
            humidity=60.0,
            pressure=1010.0,
            wind_speed=5.0,
            wind_direction=180,
        )
        weather_data = make_data(OpenF1Weather, [weather], "weather")
        issues = validate_types(weather_data)
        assert len(issues) == 1
        assert issues[0].severity == ValidationSeverity.WARNING


# ---------------------------------------------------------------------------
# Tests for validate_missing_values
# ---------------------------------------------------------------------------
class TestValidateMissingValues:
    def test_no_missing_critical_fields(self) -> None:
        laps = make_data(OpenF1Lap, [make_lap()], "laps")
        issues = validate_missing_values(laps, config=DEFAULT_CONFIG)
        assert len(issues) == 0

    def test_missing_critical_field_reported(self) -> None:
        # Use model_construct to create lap with None lap_duration
        lap = OpenF1Lap.model_construct(
            driver_number=1,
            lap_number=1,
            session_key=SESSION_KEY,
            meeting_key=MEETING_KEY,
            lap_duration=None,
            duration_sector_1=28.0,
            duration_sector_2=30.0,
            duration_sector_3=32.5,
            date_start=datetime.fromisoformat(TS),
        )
        laps = make_data(OpenF1Lap, [lap], "laps")
        issues = validate_missing_values(laps, config=DEFAULT_CONFIG)
        # Reports both individual missing field AND high missing rate (100%)
        assert len(issues) == 2
        individual_issues = [i for i in issues if "Missing critical field" in i.message]
        high_rate_issues = [i for i in issues if "High missing rate" in i.message]
        assert len(individual_issues) == 1
        assert individual_issues[0].severity == ValidationSeverity.WARNING
        assert "lap_duration" in individual_issues[0].message
        assert len(high_rate_issues) == 1
        assert high_rate_issues[0].severity == ValidationSeverity.ERROR

    def test_high_missing_rate_error(self) -> None:
        laps_list = []
        for i in range(20):
            lap = OpenF1Lap.model_construct(
                driver_number=i + 1,
                lap_number=1,
                session_key=SESSION_KEY,
                meeting_key=MEETING_KEY,
                lap_duration=90.0 if i >= 2 else None,
                duration_sector_1=28.0,
                duration_sector_2=30.0,
                duration_sector_3=32.5,
                date_start=datetime.fromisoformat(TS),
            )
            laps_list.append(lap)
        laps = make_data(OpenF1Lap, laps_list, "laps")
        issues = validate_missing_values(laps, config=DEFAULT_CONFIG)
        high_rate_issues = [i for i in issues if "High missing rate" in i.message]
        assert len(high_rate_issues) == 1
        assert high_rate_issues[0].severity == ValidationSeverity.ERROR

    def test_session_result_zero_threshold(self) -> None:
        result = OpenF1SessionResult.model_construct(
            driver_number=1,
            position=None,
            session_key=SESSION_KEY,
            meeting_key=MEETING_KEY,
            dnf=False,
        )
        results = make_data(OpenF1SessionResult, [result], "session_result")
        issues = validate_missing_values(results, config=DEFAULT_CONFIG)
        high_rate_issues = [i for i in issues if "High missing rate" in i.message]
        assert len(high_rate_issues) == 1
        assert high_rate_issues[0].severity == ValidationSeverity.ERROR

    def test_skips_unavailable_data(self) -> None:
        sessions = make_sessions_data(["Race"])
        sessions = OpenF1Data(
            endpoint="sessions",
            params={},
            retrieved_at=datetime.now(UTC),
            availability=DataAvailability.UNAVAILABLE,
            records=sessions.records,
        )
        issues = validate_missing_values(sessions, config=DEFAULT_CONFIG)
        assert len(issues) == 0


# ---------------------------------------------------------------------------
# Tests for validate_duplicates
# ---------------------------------------------------------------------------
class TestValidateDuplicates:
    def test_no_duplicates(self) -> None:
        laps = make_data(OpenF1Lap, [make_lap(1, 1), make_lap(1, 2), make_lap(2, 1)], "laps")
        issues = validate_duplicates(laps, config=DEFAULT_CONFIG)
        assert len(issues) == 0

    def test_duplicate_laps_detected(self) -> None:
        laps = make_data(OpenF1Lap, [make_lap(1, 1), make_lap(1, 1), make_lap(2, 1)], "laps")
        issues = validate_duplicates(laps, config=DEFAULT_CONFIG)
        assert len(issues) == 1
        assert issues[0].category == ValidationCategory.DUPLICATES
        assert issues[0].severity == ValidationSeverity.WARNING
        assert "Duplicate records" in issues[0].message

    def test_duplicate_positions_detected(self) -> None:
        positions = make_data(
            OpenF1Position, [make_position(1, 1), make_position(1, 1)], "position"
        )
        issues = validate_duplicates(positions, config=DEFAULT_CONFIG)
        assert len(issues) == 1
        assert issues[0].category == ValidationCategory.DUPLICATES

    def test_duplicate_session_results(self) -> None:
        results = make_data(
            OpenF1SessionResult,
            [make_session_result(1, 1), make_session_result(1, 1)],
            "session_result",
        )
        issues = validate_duplicates(results, config=DEFAULT_CONFIG)
        assert len(issues) == 1


# ---------------------------------------------------------------------------
# Tests for validate_temporal_coherence
# ---------------------------------------------------------------------------
class TestValidateTemporalCoherence:
    def test_no_future_data(self) -> None:
        as_of = datetime.now(UTC)
        sessions = make_sessions_data(["Race"])
        issues = validate_temporal_coherence(
            sessions, None, None, None, None, None, None, None, as_of=as_of, config=DEFAULT_CONFIG
        )
        assert len(issues) == 0

    def test_future_session_rejected(self) -> None:
        future = datetime.now(UTC).replace(year=2030)
        session = make_session("Race")
        session_dict = session.model_dump()
        session_dict["date_start"] = future.isoformat()
        session_dict["date_end"] = future.isoformat()
        future_session = OpenF1Session.model_validate(session_dict)
        sessions = make_data(OpenF1Session, [future_session], "sessions")
        as_of = datetime.now(UTC)
        issues = validate_temporal_coherence(
            sessions, None, None, None, None, None, None, None, as_of=as_of, config=DEFAULT_CONFIG
        )
        assert len(issues) == 2
        assert all(i.severity == ValidationSeverity.ERROR for i in issues)

    def test_lap_time_out_of_bounds_high(self) -> None:
        lap = make_lap(lap_time=350.0)
        laps = make_data(OpenF1Lap, [lap], "laps")
        sessions = make_sessions_data(["Race"])
        as_of = datetime.now(UTC)
        issues = validate_temporal_coherence(
            sessions, laps, None, None, None, None, None, None, as_of=as_of, config=DEFAULT_CONFIG
        )
        assert len(issues) == 1
        assert issues[0].category == ValidationCategory.TEMPORAL
        assert "exceeds maximum" in issues[0].message

    def test_lap_time_out_of_bounds_low(self) -> None:
        lap = make_lap(lap_time=30.0)
        laps = make_data(OpenF1Lap, [lap], "laps")
        sessions = make_sessions_data(["Race"])
        as_of = datetime.now(UTC)
        issues = validate_temporal_coherence(
            sessions, laps, None, None, None, None, None, None, as_of=as_of, config=DEFAULT_CONFIG
        )
        assert len(issues) == 1
        assert "below minimum" in issues[0].message

    def test_sector_time_out_of_bounds(self) -> None:
        lap = make_lap(sector_1=150.0)
        laps = make_data(OpenF1Lap, [lap], "laps")
        sessions = make_sessions_data(["Race"])
        as_of = datetime.now(UTC)
        issues = validate_temporal_coherence(
            sessions, laps, None, None, None, None, None, None, as_of=as_of, config=DEFAULT_CONFIG
        )
        assert len(issues) == 1
        assert "Sector 1" in issues[0].message

    def test_future_lap_date_rejected(self) -> None:
        future = datetime.now(UTC).replace(year=2030)
        lap = make_lap()
        lap_dict = lap.model_dump()
        lap_dict["date_start"] = future.isoformat()
        future_lap = OpenF1Lap.model_validate(lap_dict)
        laps = make_data(OpenF1Lap, [future_lap], "laps")
        sessions = make_sessions_data(["Race"])
        as_of = datetime.now(UTC)
        issues = validate_temporal_coherence(
            sessions, laps, None, None, None, None, None, None, as_of=as_of, config=DEFAULT_CONFIG
        )
        assert len(issues) == 1
        assert issues[0].severity == ValidationSeverity.ERROR

    def test_stint_lap_order(self) -> None:
        stint = make_stint()
        stint_dict = stint.model_dump()
        stint_dict["lap_start"] = 20
        stint_dict["lap_end"] = 10
        bad_stint = OpenF1Stint.model_validate(stint_dict)
        stints = make_data(OpenF1Stint, [bad_stint], "stints")
        sessions = make_sessions_data(["Race"])
        as_of = datetime.now(UTC)
        issues = validate_temporal_coherence(
            sessions, None, None, None, stints, None, None, None, as_of=as_of, config=DEFAULT_CONFIG
        )
        assert len(issues) == 1
        assert "lap_start > lap_end" in issues[0].message

    def test_dataset_row_temporal_coherence(self) -> None:
        """Valider un MainDatasetRow complet : tous timestamps cohérents, pas de future data."""
        from datetime import timedelta

        from f1_predict.data.openf1_schemas import (
            OpenF1Lap,
            OpenF1Position,
            OpenF1Session,
        )
        from f1_predict.data.validators import ValidationConfig, validate_temporal_coherence
        from tests.unit.test_validators import make_data

        as_of = datetime.now(UTC)

        session = OpenF1Session(
            session_key=9999,
            meeting_key=1234,
            session_name="Race",
            session_type="Race",
            date_start=(as_of - timedelta(days=1)).isoformat(),
            date_end=(as_of - timedelta(hours=2)).isoformat(),
            gmt_offset="0",
            location="Test",
            country_name="Test",
            circuit_short_name="Test",
            year=2024,
        )
        sessions = make_data(OpenF1Session, [session], "sessions")

        lap = OpenF1Lap(
            session_key=9999,
            driver_number=1,
            lap_number=1,
            lap_duration=90000,
            date_start=(as_of - timedelta(hours=3)).isoformat(),
            is_pit_out_lap=False,
            lap_time=90000,
            sector_1=25000,
            sector_2=30000,
            sector_3=35000,
            speed_trap=320,
            compound="MEDIUM",
            tyre_life=10,
        )
        laps = make_data(OpenF1Lap, [lap], "laps")

        position = OpenF1Position(
            session_key=9999,
            driver_number=1,
            position=1,
            date=(as_of - timedelta(hours=2)).isoformat(),
        )
        positions = make_data(OpenF1Position, [position], "position")

        config = ValidationConfig(
            temporal={
                "max_lap_time_seconds": 300.0,
                "min_lap_time_seconds": 40.0,
                "max_sector_time_seconds": 120.0,
                "min_sector_time_seconds": 10.0,
            },
            missing_value_thresholds={
                "laps": 0.05,
                "session_result": 0.0,
                "weather": 0.5,
                "position": 0.05,
                "intervals": 0.05,
                "stints": 0.1,
                "pit": 0.1,
            },
        )

        issues = validate_temporal_coherence(
            sessions, laps, positions, None, None, None, None, None, as_of=as_of, config=config
        )

        temporal_errors = [
            i for i in issues if i.category.value == "temporal" and i.severity.value == "error"
        ]
        assert (
            len(temporal_errors) == 0
        ), f"Erreurs temporelles: {[i.message for i in temporal_errors]}"


# ---------------------------------------------------------------------------
# Tests for validate_driver_team_coherence
# ---------------------------------------------------------------------------
class TestValidateDriverTeamCoherence:
    def test_coherent_drivers_and_laps(self) -> None:
        drivers = make_drivers_data([1, 2, 3])
        laps = make_data(OpenF1Lap, [make_lap(1), make_lap(2)], "laps")
        issues = validate_driver_team_coherence(
            drivers, laps, None, None, None, None, None, config=DEFAULT_CONFIG
        )
        assert len(issues) == 0

    def test_ghost_driver_in_laps(self) -> None:
        drivers = make_drivers_data([1, 2])
        laps = make_data(OpenF1Lap, [make_lap(1), make_lap(99)], "laps")
        issues = validate_driver_team_coherence(
            drivers, laps, None, None, None, None, None, config=DEFAULT_CONFIG
        )
        assert len(issues) == 1
        assert issues[0].category == ValidationCategory.DRIVER_TEAM
        assert "99" in issues[0].message

    def test_team_name_mismatch(self) -> None:
        driver = make_driver(1, "VER", "Red Bull")
        driver_dict = driver.model_dump()
        driver_dict["team_name"] = "Ferrari"
        driver_ferrari = OpenF1Driver.model_validate(driver_dict)
        drivers = make_data(OpenF1Driver, [driver_ferrari], "drivers")
        lap = make_lap(1)
        lap_dict = lap.model_dump()
        lap_dict["team_name"] = "Red Bull"
        from f1_predict.data.openf1_schemas import OpenF1Lap

        lap_rb = OpenF1Lap.model_validate(lap_dict)
        laps = make_data(OpenF1Lap, [lap_rb], "laps")
        issues = validate_driver_team_coherence(
            drivers, laps, None, None, None, None, None, config=DEFAULT_CONFIG
        )
        assert len(issues) == 1
        assert "Team name mismatch" in issues[0].message


# ---------------------------------------------------------------------------
# Tests for validate_session_coherence
# ---------------------------------------------------------------------------
class TestValidateSessionCoherence:
    def test_completed_race_has_results(self) -> None:
        sessions = make_sessions_data(["Race"])
        results = make_data(OpenF1SessionResult, [make_session_result(1, 1)], "session_result")
        grid = make_data(OpenF1StartingGrid, [make_starting_grid(1, 1)], "starting_grid")
        issues = validate_session_coherence(sessions, results, grid, config=DEFAULT_CONFIG)
        assert len(issues) == 0

    def test_completed_race_missing_results(self) -> None:
        sessions = make_sessions_data(["Race"])
        issues = validate_session_coherence(sessions, None, None, config=DEFAULT_CONFIG)
        # Should report both missing results AND missing grid
        assert len(issues) == 2
        result_issues = [i for i in issues if "no published results" in i.message]
        grid_issues = [i for i in issues if "no starting grid" in i.message]
        assert len(result_issues) == 1
        assert len(grid_issues) == 1
        assert result_issues[0].category == ValidationCategory.SESSION
        assert grid_issues[0].category == ValidationCategory.SESSION

    def test_completed_qualifying_missing_grid(self) -> None:
        sessions = make_sessions_data(["Qualifying"])
        issues = validate_session_coherence(sessions, None, None, config=DEFAULT_CONFIG)
        # Should report both missing results AND missing grid
        assert len(issues) == 2
        result_issues = [i for i in issues if "no published results" in i.message]
        grid_issues = [i for i in issues if "no starting grid" in i.message]
        assert len(result_issues) == 1
        assert len(grid_issues) == 1

    def test_duplicate_session_names(self) -> None:
        sessions = make_sessions_data(["Race", "Race"])
        issues = validate_session_coherence(sessions, None, None, config=DEFAULT_CONFIG)
        # Reports: missing results for both, missing grid for both, duplicate name (2 issues)
        assert len(issues) == 6
        duplicate_issues = [i for i in issues if "Duplicate session name" in i.message]
        assert len(duplicate_issues) == 2


# ---------------------------------------------------------------------------
# Tests for validate_all (integration)
# ---------------------------------------------------------------------------
class TestValidateAll:
    def test_full_validation_clean(self) -> None:
        sessions = make_sessions_data(["Race"])
        drivers = make_drivers_data([1, 2])
        laps = make_data(OpenF1Lap, [make_lap(1), make_lap(2)], "laps")
        as_of = datetime.now(UTC)

        report = validate_all(
            sessions=sessions,
            drivers=drivers,
            laps=laps,
            positions=None,
            intervals=None,
            stints=None,
            pits=None,
            weather=None,
            race_control=None,
            session_results=None,
            starting_grid=None,
            race_id="2026-18",
            as_of=as_of,
            config=DEFAULT_CONFIG,
        )

        assert report.race_id == "2026-18"
        assert not report.has_errors

    def test_full_validation_with_errors(self) -> None:
        future = datetime.now(UTC).replace(year=2030)
        session = make_session("Race")
        session_dict = session.model_dump()
        session_dict["date_start"] = future.isoformat()
        future_session = OpenF1Session.model_validate(session_dict)
        sessions = make_data(OpenF1Session, [future_session], "sessions")

        drivers = make_drivers_data([1])
        laps = make_data(OpenF1Lap, [make_lap(1)], "laps")
        as_of = datetime.now(UTC)

        report = validate_all(
            sessions=sessions,
            drivers=drivers,
            laps=laps,
            positions=None,
            intervals=None,
            stints=None,
            pits=None,
            weather=None,
            race_control=None,
            session_results=None,
            starting_grid=None,
            race_id="2026-18",
            as_of=as_of,
            config=DEFAULT_CONFIG,
        )

        assert report.has_errors
        # Only the temporal error (future session) is ERROR; missing results/grid are WARNING
        assert len(report.errors) == 1
        assert report.errors[0].category == ValidationCategory.TEMPORAL


# ---------------------------------------------------------------------------
# Tests for ValidationConfig
# ---------------------------------------------------------------------------
class TestValidationConfig:
    def test_default_config(self) -> None:
        assert DEFAULT_CONFIG.missing_values_strategy == MissingValueStrategy.REPORT_ONLY
        assert "laps" in DEFAULT_CONFIG.critical_fields
        assert DEFAULT_CONFIG.missing_value_thresholds["laps"] == 0.05
        assert DEFAULT_CONFIG.temporal["max_lap_time_seconds"] == 300.0

    def test_custom_config(self) -> None:
        custom = ValidationConfig(
            missing_values_strategy=MissingValueStrategy.FAIL_FAST,
            critical_fields={"laps": ["driver_number"]},
            missing_value_thresholds={"laps": 0.1},
            temporal={"max_lap_time_seconds": 200.0},
        )
        assert custom.missing_values_strategy == MissingValueStrategy.FAIL_FAST
        assert custom.critical_fields["laps"] == ["driver_number"]
        assert custom.missing_value_thresholds["laps"] == 0.1
        assert custom.temporal["max_lap_time_seconds"] == 200.0


# ---------------------------------------------------------------------------
# Tests for ValidationIssue
# ---------------------------------------------------------------------------
class TestValidationIssue:
    def test_issue_creation(self) -> None:
        issue = ValidationIssue(
            category=ValidationCategory.MISSING,
            severity=ValidationSeverity.ERROR,
            endpoint="laps",
            session_name="Race",
            driver_number=1,
            message="Test message",
            details={"field": "lap_duration"},
        )
        assert issue.category == ValidationCategory.MISSING
        assert issue.severity == ValidationSeverity.ERROR
        assert issue.endpoint == "laps"
        assert issue.session_name == "Race"
        assert issue.driver_number == 1
        assert issue.message == "Test message"
        assert issue.details == {"field": "lap_duration"}

    def test_to_log_dict(self) -> None:
        issue = ValidationIssue(
            category=ValidationCategory.MISSING,
            severity=ValidationSeverity.ERROR,
            endpoint="laps",
            session_name="Race",
            driver_number=1,
            message="Test message",
            details={"field": "lap_duration"},
        )
        log_dict = issue.to_log_dict()
        assert log_dict["category"] == "MISSING"
        assert log_dict["severity"] == "ERROR"
        assert log_dict["endpoint"] == "laps"
        assert log_dict["session_name"] == "Race"
        assert log_dict["driver_number"] == 1
        assert log_dict["message"] == "Test message"
        assert log_dict["details"] == {"field": "lap_duration"}
