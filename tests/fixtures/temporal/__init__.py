from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import MagicMock

import pandas as pd

from f1_predict.data.calendar import CalendarEvent, RaceCalendar
from f1_predict.data.repository import RawDataRepository
from f1_predict.domain.race import RaceContext
from f1_predict.domain.session import SessionState


def make_race_context(
    season: int = 2023,
    round_num: int = 1,
    session_state: SessionState = SessionState.POST_RACE,
    prediction_timestamp: datetime | None = None,
    has_sprint: bool = False,
    circuit: str = "Test Circuit",
) -> RaceContext:
    """Factory pour RaceContext de test."""
    start = datetime(season, 3, 3, 12, 0, tzinfo=UTC)
    end = datetime(season, 3, 5, 18, 0, tzinfo=UTC)
    if prediction_timestamp is None:
        prediction_timestamp = end + timedelta(hours=1)

    # Determine available sessions based on session_state (like the router does)
    all_sessions = ["FP1", "FP2", "FP3", "Qualifying", "RACE"]
    if has_sprint:
        all_sessions = ["FP1", "FP2", "FP3", "Qualifying", "Sprint Qualifying", "Sprint", "RACE"]

    from f1_predict.dataset.temporal import get_available_sessions_for_state

    available = get_available_sessions_for_state(all_sessions, session_state, has_sprint)
    completed = available  # For test purposes, completed = available

    return RaceContext(
        season=season,
        round=round_num,
        grand_prix="Test Grand Prix",
        country="Test",
        circuit=circuit,
        start=start,
        end=end,
        has_sprint=has_sprint,
        current_state=session_state,
        completed_sessions=tuple(completed),
        available_sessions=tuple(available),
        prediction_timestamp=prediction_timestamp,
    )


def make_calendar_event(
    season: int = 2023,
    round_num: int = 1,
    start: datetime | None = None,
    end: datetime | None = None,
    circuit: str | None = None,
) -> CalendarEvent:
    """Factory pour CalendarEvent de test."""
    if start is None:
        start = datetime(season, 3, 3, 12, 0, tzinfo=UTC)
    if end is None:
        end = datetime(season, 3, 5, 18, 0, tzinfo=UTC)
    if circuit is None:
        circuit = f"Circuit {round_num}"

    return CalendarEvent(
        season=season,
        round=round_num,
        grand_prix=f"Grand Prix {round_num}",
        country="Test",
        circuit=circuit,
        start=start,
        end=end,
        has_sprint=False,
        event_format="conventional",
    )


def make_mock_calendar(events: list[CalendarEvent] | None = None) -> MagicMock:
    """Mock RaceCalendar avec événements contrôlés."""
    mock = MagicMock(spec=RaceCalendar)
    if events is None:
        events = [make_calendar_event(2023, r) for r in range(1, 5)]

    def get_season_calendar(season: int) -> list[CalendarEvent]:
        return [e for e in events if e.season == season]

    def get_race(season: int, round_num: int) -> CalendarEvent:
        for e in events:
            if e.season == season and e.round == round_num:
                return e
        raise ValueError(f"Race not found: {season} R{round_num}")

    mock.get_season_calendar.side_effect = get_season_calendar
    mock.get_race.side_effect = get_race
    return mock


def make_session_results_df(
    season: int,
    round_num: int,
    drivers: list[dict] | None = None,
    session_name: str = "Race",
    base_time: datetime | None = None,
) -> pd.DataFrame:
    """Crée un DataFrame results style FastF1 (avec colonnes Abbreviation, TeamName, etc.)."""
    if base_time is None:
        base_time = datetime(season, 3, 5, 18, 0, tzinfo=UTC)

    if drivers is None:
        drivers = [
            {"code": "VER", "number": 1, "position": 1, "status": "Finished", "team": "Red Bull"},
            {"code": "HAM", "number": 44, "position": 2, "status": "Finished", "team": "Mercedes"},
            {"code": "LEC", "number": 16, "position": 3, "status": "Finished", "team": "Ferrari"},
            {"code": "NOR", "number": 4, "position": 4, "status": "Finished", "team": "McLaren"},
            {
                "code": "ALO",
                "number": 14,
                "position": 5,
                "status": "Finished",
                "team": "Aston Martin",
            },
        ]

    rows = []
    for i, d in enumerate(drivers):
        row = {
            "season": season,
            "round": round_num,
            "session_name": session_name,
            "Abbreviation": d["code"],
            "DriverNumber": d["number"],
            "Position": d["position"],
            "Status": d["status"],
            "TeamName": d["team"],
            "BroadcastName": d["code"],  # fallback
            "date": base_time - timedelta(minutes=5 * i),
            "session_date_end": base_time,
        }
        rows.append(row)

    return pd.DataFrame(rows)


def make_laps_df(
    season: int,
    round_num: int,
    drivers: list[str] | None = None,
    n_laps: int = 50,
    base_time: datetime | None = None,
) -> pd.DataFrame:
    """Crée un DataFrame laps style FastF1 (avec colonne 'driver')."""
    if base_time is None:
        base_time = datetime(season, 3, 5, 14, 0, tzinfo=UTC)
    if drivers is None:
        drivers = ["VER", "HAM", "LEC", "NOR", "ALO"]

    rows = []
    for driver in drivers:
        for lap in range(1, n_laps + 1):
            lap_time = base_time + timedelta(minutes=lap * 1.5)
            rows.append(
                {
                    "season": season,
                    "round": round_num,
                    "driver": driver,  # FastF1 uses 'driver' column
                    "lap_number": lap,
                    "lap_time": 90.0 + (lap % 10) * 0.1,
                    "lap_start_time": lap_time,
                    "compound": "MEDIUM",
                    "tyre_life": lap,
                }
            )

    return pd.DataFrame(rows)


def make_mock_raw_store(
    session_results: dict[tuple[int, int, str], pd.DataFrame] | None = None,
    laps_data: dict[tuple[int, int], pd.DataFrame] | None = None,
) -> MagicMock:
    """Mock RawDataRepository avec données pré-chargées."""
    mock = MagicMock(spec=RawDataRepository)

    if session_results is None:
        session_results = {}
    if laps_data is None:
        laps_data = {}

    def load(
        source: str, endpoint: str, params: dict, race_context: RaceContext, session_name: str
    ):
        key = (race_context.season, race_context.round, session_name)
        if key in session_results:
            doc = MagicMock()
            doc.payload = session_results[key].to_dict("records")
            return doc
        return None

    mock.load.side_effect = load
    return mock


def make_driver_features_expected_keys() -> set[str]:
    """Clés attendues pour features driver."""
    return {
        "driver_career_races",
        "driver_career_wins",
        "driver_career_podiums",
        "driver_career_points",
        "driver_avg_finish_last_3",
        "driver_avg_finish_last_5",
        "driver_avg_quali_last_3",
        "driver_avg_quali_last_5",
        "driver_dnf_rate_last_10",
        "driver_podium_rate_last_10",
        "driver_position_gain_last_5",
        "driver_recent_form_ewma",
        "driver_championship_position_current",
        "driver_points_current",
    }


def make_constructor_features_expected_keys() -> set[str]:
    """Clés attendues pour features constructor."""
    return {
        "constructor_career_wins",
        "constructor_career_podiums",
        "constructor_avg_finish_last_3",
        "constructor_avg_finish_last_5",
        "constructor_avg_quali_last_5",
        "constructor_dnf_rate_last_10",
        "constructor_championship_position_current",
        "constructor_points_current",
    }


def make_circuit_features_expected_keys() -> set[str]:
    """Clés attendues pour features circuit."""
    return {
        "driver_circuit_avg_finish",
        "driver_circuit_races",
        "driver_circuit_podiums",
        "constructor_circuit_avg_finish",
        "constructor_circuit_races",
    }


def make_weekend_features_expected_keys() -> set[str]:
    """Clés attendues pour features weekend."""
    return {
        "fp1_best_lap",
        "fp1_available",
        "fp2_best_lap",
        "fp2_available",
        "fp3_best_lap",
        "fp3_available",
        "quali_position",
        "quali_available",
        "quali_gap_to_pole",
        "sprint_position",
        "sprint_available",
        "sprint_grid_position",
        "sprint_points",
        "sprint_fastest_lap",
        "grid_position",
        "grid_available",
    }


def make_weather_features_expected_keys() -> set[str]:
    """Clés attendues pour features météo."""
    return {
        "forecast_air_temp",
        "forecast_track_temp",
        "forecast_humidity",
        "forecast_rain_prob",
        "forecast_wind_speed",
        "weather_available",
    }


def make_recent_form_expected_keys() -> set[str]:
    """Clés attendues pour recent form."""
    return {
        "driver_recent_form_ewma",
    }


def make_all_feature_keys() -> set[str]:
    """Toutes les clés features (hors target, provenance, temporal)."""
    keys = set()
    keys.update(make_driver_features_expected_keys())
    keys.update(make_constructor_features_expected_keys())
    keys.update(make_circuit_features_expected_keys())
    keys.update(make_weekend_features_expected_keys())
    keys.update(make_weather_features_expected_keys())
    keys.update(make_recent_form_expected_keys())
    return keys


def make_target_keys() -> set[str]:
    """Clés target qui ne doivent JAMAIS apparaître dans features."""
    return {
        "finishing_position",
        "dnf",
        "dns",
        "dsq",
        "podium",
        "top5",
        "winner",
    }


def make_temporal_keys() -> set[str]:
    """Clés de disponibilité temporelle."""
    return {
        "driver_features_available_at",
        "constructor_features_available_at",
        "circuit_features_available_at",
        "weekend_features_available_at",
        "weather_features_available_at",
        "recent_form_available_at",
        "target_available_at",
    }


def make_provenance_keys() -> set[str]:
    """Clés de provenance."""
    return {
        "data_retrieved_at",
        "fastf1_sessions_used",
        "openf1_sessions_used",
        "weather_source",
    }
