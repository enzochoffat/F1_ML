from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

import pandas as pd

from f1_predict.config.logging import get_logger
from f1_predict.data.calendar import RaceCalendar
from f1_predict.data.repository import RawDataRepository
from f1_predict.dataset.temporal import filter_historical_data
from f1_predict.domain.race import RaceContext
from f1_predict.domain.session import SessionState

if TYPE_CHECKING:
    from f1_predict.data.fastf1_client import FastF1Client

LOGGER = get_logger(__name__)


class WeekendFeatureEngine:
    """Calcul des features week-end (FE-005)."""

    def __init__(
        self,
        raw_store: RawDataRepository,
        calendar: RaceCalendar,
        fastf1_client: FastF1Client | None = None,
    ) -> None:
        self._raw = raw_store
        self._calendar = calendar
        self._fastf1 = fastf1_client
        self._logger = LOGGER

    def compute(
        self,
        driver_codes: list[str],
        driver_to_number: dict[str, int | None],
        race_context: RaceContext,
        available_sessions: tuple[str, ...],
    ) -> tuple[dict[str, dict], dict[str, datetime]]:
        """
        Features basées sur les sessions DISPONIBLES (selon session_state).
        Lecture via raw_store pour chaque session disponible.
        Retourne (features_dict, session_available_at_dict) où session_available_at_dict
        mappe chaque session à son timestamp de fin (session_end_utc).
        """
        result: dict[str, dict] = {code: self._empty_features() for code in driver_codes}
        session_available_at: dict[str, datetime] = {}

        session_map = {
            "FP1": ("fp1_best_lap", "fp1_available"),
            "FP2": ("fp2_best_lap", "fp2_available"),
            "FP3": ("fp3_best_lap", "fp3_available"),
            "Qualifying": ("quali_position", "quali_available"),
            "Sprint": ("sprint_position", "sprint_available"),
            "Sprint Qualifying": ("sprint_position", "sprint_available"),
        }

        # Récupérer les événements du calendrier pour avoir les end times des sessions
        session_end_times: dict[str, datetime] = {}
        try:
            events = self._calendar.get_season_calendar(race_context.season)
            for event in events:
                if event.round == race_context.round:
                    # Map session names to event attributes
                    # Note: CalendarEvent may have session-specific end times
                    # For now, use event.end as approximation for all sessions
                    # In a more refined version, we'd have session-specific times
                    for s in available_sessions:
                        session_end_times[s] = event.end
        except Exception:
            pass

        for session_name in available_sessions:
            if session_name not in session_map:
                continue
            lap_col, avail_col = session_map[session_name]

            # Charger laps depuis raw_store (parquet)
            laps_df = self._raw.load_parquet(
                source="fastf1",
                endpoint="laps",
                params={"session": session_name},
                race_context=race_context,
                session_name=session_name,
            )
            if laps_df is None or laps_df.empty:
                continue

            # Appliquer filtre anti-leakage (DS-004) sur les laps
            laps_df = filter_historical_data(
                laps_df,
                prediction_timestamp=race_context.prediction_timestamp,
                race_context=race_context,
                session_state=SessionState.POST_RACE,
                timestamp_columns={"laps": "lap_start_time"},
            )
            if laps_df.empty:
                continue

            # Best lap par pilote
            best_laps = laps_df.groupby("driver")["lap_time"].min().reset_index()
            best_laps["driver_code"] = best_laps["driver"].str.upper().str[:3]

            for code in result:
                row = best_laps[best_laps["driver_code"] == code]
                if not row.empty:
                    val = row.iloc[0]["lap_time"]
                    if pd.notna(val):
                        result[code][lap_col] = float(val)
                        result[code][avail_col] = True

            # Qualifying gap to pole
            if session_name == "Qualifying":
                pole_time = best_laps["lap_time"].min()
                if pd.notna(pole_time):
                    for code in result:
                        row = best_laps[best_laps["driver_code"] == code]
                        if not row.empty:
                            val = row.iloc[0]["lap_time"]
                            if pd.notna(val):
                                result[code]["quali_gap_to_pole"] = float(val - pole_time)

            # Sprint grid position / points / fastest lap
            if session_name in ("Sprint", "Sprint Qualifying"):
                doc_res = self._raw.load(
                    source="fastf1",
                    endpoint="session_info",
                    params={"session": session_name},
                    race_context=race_context,
                    session_name=session_name,
                )
                if doc_res and doc_res.payload:
                    res_df = pd.DataFrame(doc_res.payload[0].get("results_df", []))
                    # Appliquer filtre anti-leakage sur results
                    res_df = filter_historical_data(
                        res_df,
                        prediction_timestamp=race_context.prediction_timestamp,
                        race_context=race_context,
                        session_state=SessionState.POST_RACE,
                        timestamp_columns={"session_result": "date"},
                    )
                    res_df["driver_code"] = res_df["Abbreviation"].str.upper().str[:3]
                    for code in result:
                        row = res_df[res_df["driver_code"] == code]
                        if not row.empty:
                            grid = row.iloc[0].get("GridPosition")
                            if pd.notna(grid):
                                result[code]["sprint_grid_position"] = int(grid)
                            pts = row.iloc[0].get("Points")
                            if pd.notna(pts):
                                result[code]["sprint_points"] = float(pts)
                            fl = row.iloc[0].get("FastestLap")
                            if pd.notna(fl):
                                result[code]["sprint_fastest_lap"] = bool(fl)

            # Track session availability timestamp
            if session_name in session_end_times:
                session_available_at[session_name] = session_end_times[session_name]

        # Grid position (dernière session avant course = Qualifying ou Sprint)
        grid_session = "Qualifying"
        if "Sprint" in available_sessions:
            grid_session = "Sprint"
        elif "Sprint Qualifying" in available_sessions:
            grid_session = "Sprint Qualifying"

        doc_grid = self._raw.load(
            source="fastf1",
            endpoint="session_info",
            params={"session": grid_session},
            race_context=race_context,
            session_name=grid_session,
        )
        if doc_grid and doc_grid.payload:
            res_df = pd.DataFrame(doc_grid.payload[0].get("results_df", []))
            # Appliquer filtre anti-leakage
            res_df = filter_historical_data(
                res_df,
                prediction_timestamp=race_context.prediction_timestamp,
                race_context=race_context,
                session_state=SessionState.POST_RACE,
                timestamp_columns={"session_result": "date"},
            )
            # Try different column names for driver abbreviation
            abbr_col = None
            for col in ["Abbreviation", "Driver", "DriverNumber"]:
                if col in res_df.columns:
                    abbr_col = col
                    break
            if abbr_col:
                res_df["driver_code"] = res_df[abbr_col].astype(str).str.upper().str[:3]
                for code in result:
                    row = res_df[res_df["driver_code"] == code]
                    if not row.empty:
                        grid = row.iloc[0].get("GridPosition")
                        if pd.notna(grid):
                            result[code]["grid_position"] = int(grid)
                            result[code]["grid_available"] = True

            if grid_session in session_end_times:
                session_available_at[grid_session] = session_end_times[grid_session]

        return result, session_available_at

    def _empty_features(self) -> dict:
        return {
            "fp1_best_lap": None,
            "fp1_available": False,
            "fp2_best_lap": None,
            "fp2_available": False,
            "fp3_best_lap": None,
            "fp3_available": False,
            "quali_position": None,
            "quali_available": False,
            "quali_gap_to_pole": None,
            "sprint_position": None,
            "sprint_available": False,
            "sprint_grid_position": None,
            "sprint_points": None,
            "sprint_fastest_lap": None,
            "grid_position": None,
            "grid_available": False,
        }
