"""DATA-007 — Data validators.

Validation functions for raw F1 data from OpenF1 and FastF1.
Each validator checks a specific aspect of data quality.
"""

from __future__ import annotations

import contextlib
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from f1_predict.data.openf1_schemas import (
    DataAvailability,
    OpenF1Data,
    OpenF1Driver,
    OpenF1Interval,
    OpenF1Lap,
    OpenF1Pit,
    OpenF1Position,
    OpenF1RaceControl,
    OpenF1Session,
    OpenF1SessionResult,
    OpenF1StartingGrid,
    OpenF1Stint,
    OpenF1Weather,
    _OpenF1Base,
)
from f1_predict.data.repository import RawDataRepository
from f1_predict.data.validation_report import (
    MissingValueStrategy,
    ValidationCategory,
    ValidationIssue,
    ValidationReport,
    ValidationSeverity,
)
from f1_predict.domain.race import RaceContext

__all__ = [
    "ValidationConfig",
    "validate_schema",
    "validate_types",
    "validate_missing_values",
    "validate_duplicates",
    "validate_temporal_coherence",
    "validate_driver_team_coherence",
    "validate_session_coherence",
    "validate_all",
    "validate_race_data",
]

TModel = type[_OpenF1Base]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ValidationConfig:
    """Configuration for data validation."""

    missing_values_strategy: MissingValueStrategy = MissingValueStrategy.REPORT_ONLY
    critical_fields: dict[str, list[str]] = field(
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
    missing_value_thresholds: dict[str, float] = field(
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
    temporal: dict[str, Any] = field(
        default_factory=lambda: {
            "max_lap_time_seconds": 300.0,
            "min_lap_time_seconds": 40.0,
            "max_sector_time_seconds": 120.0,
            "min_sector_time_seconds": 10.0,
        }
    )
    session_order: tuple[str, ...] = (
        "Practice 1",
        "Practice 2",
        "Practice 3",
        "Sprint Qualifying",
        "Sprint Shootout",
        "Sprint",
        "Qualifying",
        "Race",
    )


DEFAULT_CONFIG = ValidationConfig()


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def _get_session_name(data: OpenF1Data[Any]) -> str | None:
    """Extract session name from data if available."""
    if not data.records:
        return None
    record = data.records[0]
    return getattr(record, "session_name", None)


def _get_driver_numbers(data: OpenF1Data[Any]) -> set[int]:
    """Extract all driver numbers from records."""
    return {dn for r in data.records if (dn := getattr(r, "driver_number", None)) is not None}


def _create_issue(
    category: ValidationCategory,
    severity: ValidationSeverity,
    endpoint: str,
    session_name: str | None,
    driver_number: int | None,
    message: str,
    **details: Any,
) -> ValidationIssue:
    """Create a validation issue."""
    return ValidationIssue(
        category=category,
        severity=severity,
        endpoint=endpoint,
        session_name=session_name,
        driver_number=driver_number,
        message=message,
        details=details,
    )


# ---------------------------------------------------------------------------
# Validator: Schema (Pydantic validation already done at load time)
# ---------------------------------------------------------------------------
def validate_schema(
    data: OpenF1Data[Any],
    *,
    config: ValidationConfig | None = None,
) -> list[ValidationIssue]:
    """Validate schema compliance via Pydantic (already done at load).

    This validator reports on:
    - Skipped rows during parsing
    - Unknown fields received from API
    - Missing declared fields (partial data)
    """
    issues: list[ValidationIssue] = []
    endpoint = data.endpoint
    session_name = _get_session_name(data)

    if data.skipped_rows > 0:
        issues.append(
            _create_issue(
                category=ValidationCategory.SCHEMA,
                severity=ValidationSeverity.WARNING,
                endpoint=endpoint,
                session_name=session_name,
                driver_number=None,
                message=f"{data.skipped_rows} rows skipped during parsing",
                skipped_rows=data.skipped_rows,
            )
        )

    if data.unknown_fields:
        issues.append(
            _create_issue(
                category=ValidationCategory.SCHEMA,
                severity=ValidationSeverity.INFO,
                endpoint=endpoint,
                session_name=session_name,
                driver_number=None,
                message=f"Unknown fields received from API: {sorted(data.unknown_fields)}",
                unknown_fields=sorted(data.unknown_fields),
            )
        )

    if data.records:
        all_missing: set[str] = set()
        for record in data.records:
            model_cls = type(record)
            for field_name in record.missing_fields():
                field_info = model_cls.model_fields.get(field_name)
                # Only report missing fields that are required (no default)
                if field_info is not None and field_info.is_required():
                    all_missing.add(field_name)
        if all_missing:
            issues.append(
                _create_issue(
                    category=ValidationCategory.SCHEMA,
                    severity=ValidationSeverity.WARNING,
                    endpoint=endpoint,
                    session_name=session_name,
                    driver_number=None,
                    message=f"Missing required fields: {sorted(all_missing)}",
                    missing_fields=sorted(all_missing),
                )
            )

    return issues


# ---------------------------------------------------------------------------
# Validator: Types
# ---------------------------------------------------------------------------
def validate_types(
    data: OpenF1Data[Any],
    *,
    config: ValidationConfig | None = None,
) -> list[ValidationIssue]:
    """Validate field types match expectations."""
    issues: list[ValidationIssue] = []
    endpoint = data.endpoint
    session_name = _get_session_name(data)

    for record in data.records:
        driver_number = getattr(record, "driver_number", None)

        if isinstance(record, OpenF1Lap):
            lap_time = getattr(record, "lap_duration", None)
            if lap_time is not None and not isinstance(lap_time, (int, float)):
                issues.append(
                    _create_issue(
                        ValidationCategory.TYPES,
                        ValidationSeverity.ERROR,
                        endpoint,
                        session_name,
                        driver_number,
                        f"lap_duration has invalid type: {type(lap_time).__name__}",
                        expected="float",
                        actual=type(lap_time).__name__,
                    )
                )
            for sector in ("duration_sector_1", "duration_sector_2", "duration_sector_3"):
                val = getattr(record, sector, None)
                if val is not None and not isinstance(val, (int, float)):
                    issues.append(
                        _create_issue(
                            ValidationCategory.TYPES,
                            ValidationSeverity.WARNING,
                            endpoint,
                            session_name,
                            driver_number,
                            f"{sector} has invalid type: {type(val).__name__}",
                            expected="float",
                            actual=type(val).__name__,
                        )
                    )

        elif isinstance(record, OpenF1SessionResult):
            pos = getattr(record, "position", None)
            if pos is not None and not isinstance(pos, int):
                issues.append(
                    _create_issue(
                        ValidationCategory.TYPES,
                        ValidationSeverity.ERROR,
                        endpoint,
                        session_name,
                        driver_number,
                        f"position has invalid type: {type(pos).__name__}",
                        expected="int",
                        actual=type(pos).__name__,
                    )
                )

        elif isinstance(record, OpenF1Weather):
            for field in (
                "air_temperature",
                "track_temperature",
                "humidity",
                "pressure",
                "wind_speed",
            ):
                val = getattr(record, field, None)
                if val is not None and not isinstance(val, (int, float)):
                    issues.append(
                        _create_issue(
                            ValidationCategory.TYPES,
                            ValidationSeverity.WARNING,
                            endpoint,
                            session_name,
                            driver_number,
                            f"{field} has invalid type: {type(val).__name__}",
                            expected="float",
                            actual=type(val).__name__,
                        )
                    )

        elif isinstance(record, OpenF1Position):
            pos = getattr(record, "position", None)
            if pos is not None and not isinstance(pos, int):
                issues.append(
                    _create_issue(
                        ValidationCategory.TYPES,
                        ValidationSeverity.ERROR,
                        endpoint,
                        session_name,
                        driver_number,
                        f"position has invalid type: {type(pos).__name__}",
                        expected="int",
                        actual=type(pos).__name__,
                    )
                )

        elif isinstance(record, OpenF1Interval):
            for field in ("interval", "gap_to_leader"):
                val = getattr(record, field, None)
                if val is not None and not isinstance(val, (int, float, str)):
                    issues.append(
                        _create_issue(
                            ValidationCategory.TYPES,
                            ValidationSeverity.WARNING,
                            endpoint,
                            session_name,
                            driver_number,
                            f"{field} has invalid type: {type(val).__name__}",
                            expected="float|str",
                            actual=type(val).__name__,
                        )
                    )

        elif isinstance(record, OpenF1Stint):
            stint_num = getattr(record, "stint_number", None)
            if stint_num is not None and not isinstance(stint_num, int):
                issues.append(
                    _create_issue(
                        ValidationCategory.TYPES,
                        ValidationSeverity.WARNING,
                        endpoint,
                        session_name,
                        driver_number,
                        f"stint_number has invalid type: {type(stint_num).__name__}",
                        expected="int",
                        actual=type(stint_num).__name__,
                    )
                )
            compound = getattr(record, "compound", None)
            if compound is not None and not isinstance(compound, str):
                issues.append(
                    _create_issue(
                        ValidationCategory.TYPES,
                        ValidationSeverity.WARNING,
                        endpoint,
                        session_name,
                        driver_number,
                        f"compound has invalid type: {type(compound).__name__}",
                        expected="str",
                        actual=type(compound).__name__,
                    )
                )

        elif isinstance(record, OpenF1Pit):
            for field in ("lap_number", "pit_duration", "lane_duration"):
                val = getattr(record, field, None)
                if val is not None and not isinstance(val, (int, float)):
                    issues.append(
                        _create_issue(
                            ValidationCategory.TYPES,
                            ValidationSeverity.WARNING,
                            endpoint,
                            session_name,
                            driver_number,
                            f"{field} has invalid type: {type(val).__name__}",
                            expected="float",
                            actual=type(val).__name__,
                        )
                    )

    return issues


# ---------------------------------------------------------------------------
# Validator: Missing Values
# ---------------------------------------------------------------------------
def validate_missing_values(
    data: OpenF1Data[Any],
    *,
    config: ValidationConfig | None = None,
) -> list[ValidationIssue]:
    """Validate critical fields are not missing."""
    cfg = config or DEFAULT_CONFIG
    issues: list[ValidationIssue] = []
    endpoint = data.endpoint
    session_name = _get_session_name(data)

    if data.availability != DataAvailability.AVAILABLE:
        return issues

    critical = cfg.critical_fields.get(endpoint, [])
    if not critical:
        return issues

    threshold = cfg.missing_value_thresholds.get(endpoint, 0.05)
    n_records = len(data.records)
    if n_records == 0:
        return issues

    missing_counts: dict[str, int] = defaultdict(int)
    for record in data.records:
        driver_number = getattr(record, "driver_number", None)
        for field_name in critical:
            val = getattr(record, field_name, None)
            if val is None:
                missing_counts[field_name] += 1
                issues.append(
                    _create_issue(
                        ValidationCategory.MISSING,
                        ValidationSeverity.WARNING,
                        endpoint,
                        session_name,
                        driver_number,
                        f"Missing critical field: {field_name}",
                        field=field_name,
                    )
                )

    for field_name, count in missing_counts.items():
        ratio = count / n_records
        if ratio > threshold:
            issues.append(
                _create_issue(
                    ValidationCategory.MISSING,
                    ValidationSeverity.ERROR,
                    endpoint,
                    session_name,
                    None,
                    f"High missing rate for {field_name}: {ratio:.1%} ({count}/{n_records})",
                    field=field_name,
                    missing_count=count,
                    total_count=n_records,
                    missing_ratio=ratio,
                    threshold=threshold,
                )
            )

    return issues


# ---------------------------------------------------------------------------
# Validator: Duplicates
# ---------------------------------------------------------------------------
def validate_duplicates(
    data: OpenF1Data[Any],
    *,
    config: ValidationConfig | None = None,
) -> list[ValidationIssue]:
    """Detect duplicate records by business keys."""
    issues: list[ValidationIssue] = []
    endpoint = data.endpoint
    session_name = _get_session_name(data)

    if not data.records:
        return issues

    key_funcs: dict[str, Callable[[Any], tuple]] = {
        "laps": lambda r: (r.session_key, r.driver_number, r.lap_number),
        "position": lambda r: (r.session_key, r.driver_number, r.date),
        "intervals": lambda r: (r.session_key, r.driver_number, r.date),
        "stints": lambda r: (r.session_key, r.driver_number, r.stint_number),
        "pit": lambda r: (r.session_key, r.driver_number, r.lap_number, r.date),
        "session_result": lambda r: (r.session_key, r.driver_number),
        "weather": lambda r: (r.session_key, r.date),
        "race_control": lambda r: (r.session_key, r.date, r.category, r.message),
    }

    key_func = key_funcs.get(endpoint)
    if key_func is None:
        return issues

    seen: dict[tuple, list[int]] = defaultdict(list)
    for idx, record in enumerate(data.records):
        try:
            key = key_func(record)
            seen[key].append(idx)
        except AttributeError:
            continue

    for key, indices in seen.items():
        if len(indices) > 1:
            driver_number = key[1] if len(key) > 1 else None
            issues.append(
                _create_issue(
                    ValidationCategory.DUPLICATES,
                    ValidationSeverity.WARNING,
                    endpoint,
                    session_name,
                    driver_number,
                    f"Duplicate records found: {len(indices)} records with key {key}",
                    duplicate_count=len(indices),
                    key=key,
                    indices=indices,
                )
            )

    return issues


# ---------------------------------------------------------------------------
# Validator: Temporal Coherence
# ---------------------------------------------------------------------------
def validate_temporal_coherence(
    sessions: OpenF1Data[OpenF1Session],
    laps: OpenF1Data[OpenF1Lap] | None,
    positions: OpenF1Data[OpenF1Position] | None,
    intervals: OpenF1Data[OpenF1Interval] | None,
    stints: OpenF1Data[OpenF1Stint] | None,
    pits: OpenF1Data[OpenF1Pit] | None,
    weather: OpenF1Data[OpenF1Weather] | None,
    race_control: OpenF1Data[OpenF1RaceControl] | None,
    *,
    as_of: datetime,
    config: ValidationConfig | None = None,
) -> list[ValidationIssue]:
    """Validate temporal coherence: no future data, session ordering, lap times in bounds."""
    cfg = config or DEFAULT_CONFIG
    issues: list[ValidationIssue] = []
    temporal_cfg = cfg.temporal

    max_lap_time = temporal_cfg["max_lap_time_seconds"]
    min_lap_time = temporal_cfg["min_lap_time_seconds"]
    max_sector_time = temporal_cfg["max_sector_time_seconds"]
    min_sector_time = temporal_cfg["min_sector_time_seconds"]

    if sessions.records:
        for session in sessions.records:
            if session.date_end and session.date_end > as_of:
                issues.append(
                    _create_issue(
                        ValidationCategory.TEMPORAL,
                        ValidationSeverity.ERROR,
                        "sessions",
                        session.session_name,
                        None,
                        "Session end date is in the future relative to as_of",
                        session_end=session.date_end.isoformat(),
                        as_of=as_of.isoformat(),
                    )
                )
            if session.date_start > as_of:
                issues.append(
                    _create_issue(
                        ValidationCategory.TEMPORAL,
                        ValidationSeverity.ERROR,
                        "sessions",
                        session.session_name,
                        None,
                        "Session start date is in the future relative to as_of",
                        session_start=session.date_start.isoformat(),
                        as_of=as_of.isoformat(),
                    )
                )

    if laps and laps.records:
        for lap in laps.records:
            driver_number = lap.driver_number
            session_name = getattr(lap, "session_name", None)

            if lap.lap_duration is not None:
                if lap.lap_duration > max_lap_time:
                    issues.append(
                        _create_issue(
                            ValidationCategory.TEMPORAL,
                            ValidationSeverity.WARNING,
                            "laps",
                            session_name,
                            driver_number,
                            f"Lap time exceeds maximum: {lap.lap_duration:.1f}s > {max_lap_time}s",
                            lap_time=lap.lap_duration,
                            max_allowed=max_lap_time,
                        )
                    )
                if lap.lap_duration < min_lap_time:
                    issues.append(
                        _create_issue(
                            ValidationCategory.TEMPORAL,
                            ValidationSeverity.WARNING,
                            "laps",
                            session_name,
                            driver_number,
                            f"Lap time below minimum: {lap.lap_duration:.1f}s < {min_lap_time}s",
                            lap_time=lap.lap_duration,
                            min_allowed=min_lap_time,
                        )
                    )

            for sector_num in (1, 2, 3):
                sector_time = getattr(lap, f"duration_sector_{sector_num}", None)
                if sector_time is not None:
                    if sector_time > max_sector_time:
                        issues.append(
                            _create_issue(
                                ValidationCategory.TEMPORAL,
                                ValidationSeverity.WARNING,
                                "laps",
                                session_name,
                                driver_number,
                                (
                                    f"Sector {sector_num} time exceeds maximum: "
                                    f"{sector_time:.1f}s > {max_sector_time}s"
                                ),
                                sector=sector_num,
                                sector_time=sector_time,
                                max_allowed=max_sector_time,
                            )
                        )
                    if sector_time < min_sector_time:
                        issues.append(
                            _create_issue(
                                ValidationCategory.TEMPORAL,
                                ValidationSeverity.WARNING,
                                "laps",
                                session_name,
                                driver_number,
                                (
                                    f"Sector {sector_num} time below minimum: "
                                    f"{sector_time:.1f}s < {min_sector_time}s"
                                ),
                                sector=sector_num,
                                sector_time=sector_time,
                                min_allowed=min_sector_time,
                            )
                        )

            if lap.date_start and lap.date_start > as_of:
                issues.append(
                    _create_issue(
                        ValidationCategory.TEMPORAL,
                        ValidationSeverity.ERROR,
                        "laps",
                        session_name,
                        driver_number,
                        "Lap start date is in the future relative to as_of",
                        lap_start=lap.date_start.isoformat(),
                        as_of=as_of.isoformat(),
                    )
                )

    for endpoint, data in [
        ("position", positions),
        ("intervals", intervals),
        ("pit", pits),
        ("weather", weather),
        ("race_control", race_control),
    ]:
        if data and data.records:
            session_name = _get_session_name(data)
            date_field = "date"
            for record in data.records:
                dn: int | None = getattr(record, "driver_number", None)
                record_date = getattr(record, date_field, None)
                if record_date and record_date > as_of:
                    issues.append(
                        _create_issue(
                            ValidationCategory.TEMPORAL,
                            ValidationSeverity.ERROR,
                            endpoint,
                            session_name,
                            dn,
                            "Record date is in the future relative to as_of",
                            record_date=record_date.isoformat(),
                            as_of=as_of.isoformat(),
                        )
                    )

    if stints and stints.records:
        session_name = _get_session_name(stints)
        for stint in stints.records:
            driver_number = stint.driver_number
            if (
                stint.lap_start is not None
                and stint.lap_end is not None
                and stint.lap_start > stint.lap_end
            ):
                issues.append(
                    _create_issue(
                        ValidationCategory.TEMPORAL,
                        ValidationSeverity.WARNING,
                        "stints",
                        session_name,
                        driver_number,
                        f"Stint lap_start > lap_end: {stint.lap_start} > {stint.lap_end}",
                        lap_start=stint.lap_start,
                        lap_end=stint.lap_end,
                    )
                )

    return issues


# ---------------------------------------------------------------------------
# Validator: Driver/Team Coherence
# ---------------------------------------------------------------------------
def validate_driver_team_coherence(
    drivers: OpenF1Data[OpenF1Driver],
    laps: OpenF1Data[OpenF1Lap] | None,
    positions: OpenF1Data[OpenF1Position] | None,
    intervals: OpenF1Data[OpenF1Interval] | None,
    stints: OpenF1Data[OpenF1Stint] | None,
    pits: OpenF1Data[OpenF1Pit] | None,
    session_results: OpenF1Data[OpenF1SessionResult] | None,
    *,
    config: ValidationConfig | None = None,
) -> list[ValidationIssue]:
    """Validate driver/team coherence across endpoints."""
    issues: list[ValidationIssue] = []

    if not drivers.records:
        return issues

    driver_info: dict[int, dict[str, Any]] = {}
    for d in drivers.records:
        driver_info[d.driver_number] = {
            "broadcast_name": d.broadcast_name,
            "full_name": d.full_name,
            "team_name": d.team_name,
            "team_colour": d.team_colour,
        }

    valid_driver_numbers = set(driver_info.keys())

    for endpoint, data in [
        ("laps", laps),
        ("position", positions),
        ("intervals", intervals),
        ("stints", stints),
        ("pit", pits),
        ("session_result", session_results),
    ]:
        if not data or not data.records:
            continue

        session_name = _get_session_name(data)
        found_drivers = _get_driver_numbers(data)

        missing = found_drivers - valid_driver_numbers
        for dn in missing:
            issues.append(
                _create_issue(
                    ValidationCategory.DRIVER_TEAM,
                    ValidationSeverity.WARNING,
                    endpoint,
                    session_name,
                    dn,
                    f"Driver {dn} appears in {endpoint} but not in drivers list",
                )
            )

        for dn in found_drivers:
            if dn in driver_info:
                info = driver_info[dn]
                if info["team_name"]:
                    for record in data.records:
                        if getattr(record, "driver_number", None) == dn:
                            record_team = getattr(record, "team_name", None)
                            if record_team and record_team != info["team_name"]:
                                issues.append(
                                    _create_issue(
                                        ValidationCategory.DRIVER_TEAM,
                                        ValidationSeverity.WARNING,
                                        endpoint,
                                        session_name,
                                        dn,
                                        (
                                            f"Team name mismatch: drivers says '{info['team_name']}', "
                                            f"{endpoint} says '{record_team}'"
                                        ),
                                        expected_team=info["team_name"],
                                        actual_team=record_team,
                                    )
                                )
                                break

    if drivers.records:
        team_per_driver: dict[int, str] = {}
        for d in drivers.records:
            if d.team_name:
                if d.driver_number in team_per_driver:
                    if team_per_driver[d.driver_number] != d.team_name:
                        issues.append(
                            _create_issue(
                                ValidationCategory.DRIVER_TEAM,
                                ValidationSeverity.WARNING,
                                "drivers",
                                None,
                                d.driver_number,
                                (
                                    f"Driver {d.driver_number} has multiple team_names "
                                    "in drivers endpoint"
                                ),
                                team_names=[team_per_driver[d.driver_number], d.team_name],
                            )
                        )
                else:
                    team_per_driver[d.driver_number] = d.team_name

    return issues


# ---------------------------------------------------------------------------
# Validator: Session Coherence
# ---------------------------------------------------------------------------
def validate_session_coherence(
    sessions: OpenF1Data[OpenF1Session],
    session_results: OpenF1Data[OpenF1SessionResult] | None,
    starting_grid: OpenF1Data[OpenF1StartingGrid] | None,
    *,
    config: ValidationConfig | None = None,
) -> list[ValidationIssue]:
    """Validate session-level coherence: results published, grid available, etc."""
    cfg = config or DEFAULT_CONFIG
    issues: list[ValidationIssue] = []

    if not sessions.records:
        return issues

    session_order = {name: i for i, name in enumerate(cfg.session_order)}
    completed_sessions = []
    for session in sessions.records:
        if session.date_end and session.date_end <= datetime.now(UTC):
            completed_sessions.append(session)

    completed_sessions.sort(key=lambda s: session_order.get(s.session_name, 999))

    # Check for missing session results
    result_sessions = set()
    if session_results and session_results.records:
        result_sessions = {r.session_key for r in session_results.records}
    for session in completed_sessions:
        if (
            session.session_name in ("Race", "Qualifying", "Sprint", "Sprint Qualifying")
            and session.session_key not in result_sessions
        ):
            issues.append(
                _create_issue(
                    ValidationCategory.SESSION,
                    ValidationSeverity.WARNING,
                    "session_result",
                    session.session_name,
                    None,
                    f"Completed session {session.session_name} has no published results",
                    session_key=session.session_key,
                )
            )

    # Check for missing starting grid
    grid_sessions = set()
    if starting_grid and starting_grid.records:
        grid_sessions = {r.session_key for r in starting_grid.records}
    for session in completed_sessions:
        if (
            session.session_name in ("Race", "Qualifying", "Sprint", "Sprint Qualifying")
            and session.session_key not in grid_sessions
        ):
            issues.append(
                _create_issue(
                    ValidationCategory.SESSION,
                    ValidationSeverity.WARNING,
                    "starting_grid",
                    session.session_name,
                    None,
                    f"Completed session {session.session_name} has no starting grid",
                    session_key=session.session_key,
                )
            )

    session_names = [s.session_name for s in sessions.records]
    for name in session_names:
        count = session_names.count(name)
        if count > 1:
            issues.append(
                _create_issue(
                    ValidationCategory.SESSION,
                    ValidationSeverity.WARNING,
                    "sessions",
                    name,
                    None,
                    f"Duplicate session name in calendar: {name} appears {count} times",
                    count=count,
                )
            )

    return issues


# ---------------------------------------------------------------------------
# Orchestrator: validate_all
# ---------------------------------------------------------------------------
def validate_all(
    sessions: OpenF1Data[OpenF1Session],
    drivers: OpenF1Data[OpenF1Driver],
    laps: OpenF1Data[OpenF1Lap] | None,
    positions: OpenF1Data[OpenF1Position] | None,
    intervals: OpenF1Data[OpenF1Interval] | None,
    stints: OpenF1Data[OpenF1Stint] | None,
    pits: OpenF1Data[OpenF1Pit] | None,
    weather: OpenF1Data[OpenF1Weather] | None,
    race_control: OpenF1Data[OpenF1RaceControl] | None,
    session_results: OpenF1Data[OpenF1SessionResult] | None,
    starting_grid: OpenF1Data[OpenF1StartingGrid] | None,
    *,
    race_id: str,
    as_of: datetime,
    config: ValidationConfig | None = None,
) -> ValidationReport:
    """Run all validators and return a consolidated report."""
    all_issues: list[ValidationIssue] = []

    all_issues.extend(validate_schema(sessions, config=config))
    all_issues.extend(validate_schema(drivers, config=config))
    if laps:
        all_issues.extend(validate_schema(laps, config=config))
    if positions:
        all_issues.extend(validate_schema(positions, config=config))
    if intervals:
        all_issues.extend(validate_schema(intervals, config=config))
    if stints:
        all_issues.extend(validate_schema(stints, config=config))
    if pits:
        all_issues.extend(validate_schema(pits, config=config))
    if weather:
        all_issues.extend(validate_schema(weather, config=config))
    if race_control:
        all_issues.extend(validate_schema(race_control, config=config))
    if session_results:
        all_issues.extend(validate_schema(session_results, config=config))
    if starting_grid:
        all_issues.extend(validate_schema(starting_grid, config=config))

    all_issues.extend(validate_types(sessions, config=config))
    all_issues.extend(validate_types(drivers, config=config))
    if laps:
        all_issues.extend(validate_types(laps, config=config))
    if positions:
        all_issues.extend(validate_types(positions, config=config))
    if intervals:
        all_issues.extend(validate_types(intervals, config=config))
    if stints:
        all_issues.extend(validate_types(stints, config=config))
    if pits:
        all_issues.extend(validate_types(pits, config=config))
    if weather:
        all_issues.extend(validate_types(weather, config=config))
    if race_control:
        all_issues.extend(validate_types(race_control, config=config))
    if session_results:
        all_issues.extend(validate_types(session_results, config=config))
    if starting_grid:
        all_issues.extend(validate_types(starting_grid, config=config))

    all_issues.extend(validate_missing_values(sessions, config=config))
    all_issues.extend(validate_missing_values(drivers, config=config))
    if laps:
        all_issues.extend(validate_missing_values(laps, config=config))
    if positions:
        all_issues.extend(validate_missing_values(positions, config=config))
    if intervals:
        all_issues.extend(validate_missing_values(intervals, config=config))
    if stints:
        all_issues.extend(validate_missing_values(stints, config=config))
    if pits:
        all_issues.extend(validate_missing_values(pits, config=config))
    if weather:
        all_issues.extend(validate_missing_values(weather, config=config))
    if race_control:
        all_issues.extend(validate_missing_values(race_control, config=config))
    if session_results:
        all_issues.extend(validate_missing_values(session_results, config=config))
    if starting_grid:
        all_issues.extend(validate_missing_values(starting_grid, config=config))

    all_issues.extend(validate_duplicates(sessions, config=config))
    all_issues.extend(validate_duplicates(drivers, config=config))
    if laps:
        all_issues.extend(validate_duplicates(laps, config=config))
    if positions:
        all_issues.extend(validate_duplicates(positions, config=config))
    if intervals:
        all_issues.extend(validate_duplicates(intervals, config=config))
    if stints:
        all_issues.extend(validate_duplicates(stints, config=config))
    if pits:
        all_issues.extend(validate_duplicates(pits, config=config))
    if weather:
        all_issues.extend(validate_duplicates(weather, config=config))
    if race_control:
        all_issues.extend(validate_duplicates(race_control, config=config))
    if session_results:
        all_issues.extend(validate_duplicates(session_results, config=config))
    if starting_grid:
        all_issues.extend(validate_duplicates(starting_grid, config=config))

    all_issues.extend(
        validate_temporal_coherence(
            sessions,
            laps,
            positions,
            intervals,
            stints,
            pits,
            weather,
            race_control,
            as_of=as_of,
            config=config,
        )
    )

    all_issues.extend(
        validate_driver_team_coherence(
            drivers,
            laps,
            positions,
            intervals,
            stints,
            pits,
            session_results,
            config=config,
        )
    )

    all_issues.extend(
        validate_session_coherence(
            sessions,
            session_results,
            starting_grid,
            config=config,
        )
    )

    return ValidationReport(
        race_id=race_id,
        generated_at=datetime.now(UTC),
        issues=tuple(all_issues),
    )


# ---------------------------------------------------------------------------
# High-level entry point: validate_race_data
# ---------------------------------------------------------------------------
async def validate_race_data(
    race_context: RaceContext,
    raw_repo: RawDataRepository,
    *,
    as_of: datetime,
    strategy: MissingValueStrategy = MissingValueStrategy.REPORT_ONLY,
    config: ValidationConfig | None = None,
) -> ValidationReport:
    """High-level validation entry point.

    Loads all data for a race from the raw repository and runs full validation.
    This is a pure function - no side effects, fully testable.
    """
    from f1_predict.data.openf1_schemas import DataAvailability

    cfg = config or DEFAULT_CONFIG
    cfg = ValidationConfig(
        missing_values_strategy=strategy,
        critical_fields=cfg.critical_fields,
        missing_value_thresholds=cfg.missing_value_thresholds,
        temporal=cfg.temporal,
        session_order=cfg.session_order,
    )

    race_id = race_context.race_id

    def load_endpoint(source: str, endpoint: str, session_name: str | None = None):
        """Helper to load data from raw repository."""
        params = {"session": session_name} if session_name else {}
        doc = raw_repo.load(
            source=source,
            endpoint=endpoint,
            params=params,
            race_context=race_context,
            session_name=session_name,
        )
        if doc is None:
            return None
        return doc.payload

    sessions_data = load_endpoint("fastf1", "session_info")
    drivers_data = load_endpoint("fastf1", "drivers")
    laps_data = load_endpoint("fastf1", "laps")
    _ = load_endpoint("fastf1", "telemetry")
    weather_data = load_endpoint("fastf1", "weather")

    def to_openf1_data(
        payload: list[dict[str, Any]] | None,
        model: TModel,
    ) -> OpenF1Data[Any] | None:
        if not payload:
            return None
        records = []
        for row in payload:
            with contextlib.suppress(Exception):
                records.append(model.model_validate(row))
        return OpenF1Data(
            endpoint=model.__name__.lower(),
            params={},
            retrieved_at=datetime.now(UTC),
            availability=DataAvailability.AVAILABLE,
            records=tuple(records),
        )

    sessions = to_openf1_data(sessions_data, OpenF1Session)
    drivers = to_openf1_data(drivers_data, OpenF1Driver)
    laps = to_openf1_data(laps_data, OpenF1Lap)
    positions = None
    intervals = None
    stints = None
    pits = None
    weather = to_openf1_data(weather_data, OpenF1Weather)
    race_control = None
    session_results = None
    starting_grid = None

    if not sessions or not drivers:
        return ValidationReport.empty(race_id)

    return validate_all(
        sessions=sessions,
        drivers=drivers,
        laps=laps,
        positions=positions,
        intervals=intervals,
        stints=stints,
        pits=pits,
        weather=weather,
        race_control=race_control,
        session_results=session_results,
        starting_grid=starting_grid,
        race_id=race_id,
        as_of=as_of,
        config=cfg,
    )
