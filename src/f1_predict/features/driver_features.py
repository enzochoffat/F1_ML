from __future__ import annotations

from datetime import UTC, datetime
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


class DriverFeatureEngine:
    """Calcul des features pilote (FE-001)."""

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
        race_context: RaceContext,
        as_of: datetime,
    ) -> tuple[dict[str, dict], datetime | None]:
        """
        Calcule toutes les features driver pour une liste de pilotes.
        Utilise UNIQUEMENT raw_store (pas d'appel FastF1 direct).
        Retourne (features_dict, available_at) où available_at est le timestamp
        de la dernière course utilisée pour calculer les features.
        """
        result: dict[str, dict] = {code: self._empty_features() for code in driver_codes}

        # 1. Récupérer toutes les courses terminées avant as_of
        historical_races = self._get_completed_races_before(as_of, race_context.season)
        if not historical_races:
            return result, None

        # 2. Charger results_df pour chaque course via raw_store
        all_results = []
        race_end_times: list[datetime] = []
        for season, round_num in historical_races:
            # Get event info from calendar for proper RaceContext
            try:
                event = self._calendar.get_race(season, round_num)
                ctx = RaceContext(
                    season=event.season,
                    round=event.round,
                    grand_prix=event.grand_prix,
                    country=event.country,
                    circuit=event.circuit,
                    start=event.start,
                    end=event.end,
                    prediction_timestamp=event.end,  # Use race end as prediction timestamp
                )
                race_end_times.append(event.end)
            except Exception:
                # Fallback minimal context
                ctx = RaceContext(
                    season=season,
                    round=round_num,
                    grand_prix=f"round-{round_num}",
                    country="unknown",
                    circuit="unknown",
                    start=datetime.now(UTC),
                    end=datetime.now(UTC),
                    prediction_timestamp=datetime.now(UTC),
                )
            doc = self._raw.load(
                source="fastf1",
                endpoint="session_info",
                params={"session": "Race"},
                race_context=ctx,
                session_name="Race",
            )
            if doc and doc.payload:
                all_results.extend(doc.payload[0].get("results_df", []))

        if not all_results:
            return result, None

        df = pd.DataFrame(all_results)
        df["driver_code"] = df["Abbreviation"].str.upper().str[:3]
        df["position"] = pd.to_numeric(df["Position"], errors="coerce")
        df["status"] = df["Status"].fillna("").str.lower()
        df["dnf"] = df["status"].str.contains("accident|mechanical|retired", regex=True)
        df["dns"] = df["status"].str.contains("did not start", regex=True)
        df["dsq"] = df["status"].str.contains("disqualified", regex=True)
        df["podium"] = df["position"] <= 3
        df["points"] = df.apply(self._points_from_position, axis=1)

        # Trier par date (approximation via season/round)
        df = df.sort_values(["season", "round"])

        # 3. Appliquer filtre anti-leakage (DS-004)
        # On filtre par prediction_timestamp = as_of (buffer 5 min géré dans filter_historical_data)
        df = filter_historical_data(
            df,
            prediction_timestamp=as_of,
            race_context=race_context,
            session_state=SessionState.POST_RACE,
            timestamp_columns={"session_result": "date"},
        )

        for code in result:
            driver_df = df[df["driver_code"] == code].copy()
            if driver_df.empty:
                continue

            # Career
            result[code]["driver_career_races"] = len(driver_df)
            result[code]["driver_career_wins"] = int((driver_df["position"] == 1).sum())
            result[code]["driver_career_podiums"] = int(driver_df["podium"].sum())
            result[code]["driver_career_points"] = float(driver_df["points"].sum())
            result[code]["driver_dnf_rate_last_10"] = (
                float(driver_df.tail(10)["dnf"].mean()) if len(driver_df) >= 1 else None
            )
            result[code]["driver_podium_rate_last_10"] = (
                float(driver_df.tail(10)["podium"].mean()) if len(driver_df) >= 1 else None
            )

            # Last 3/5 finishes
            last3 = driver_df.tail(3)["position"].dropna()
            last5 = driver_df.tail(5)["position"].dropna()
            result[code]["driver_avg_finish_last_3"] = (
                float(last3.mean()) if len(last3) >= 1 else None
            )
            result[code]["driver_avg_finish_last_5"] = (
                float(last5.mean()) if len(last5) >= 1 else None
            )

            # Qualifying avg - besoin quali results (TODO v2)
            result[code]["driver_avg_quali_last_3"] = None
            result[code]["driver_avg_quali_last_5"] = None

            # Position gain last 5 (grid vs finish) - nécessite grid data (TODO v2)
            result[code]["driver_position_gain_last_5"] = None

            # Championship position current (TODO v2: standings)
            result[code]["driver_championship_position_current"] = None
            result[code]["driver_points_current"] = None

        # available_at = max end time des courses utilisées (après filtrage)
        available_at = max(race_end_times) if race_end_times else None

        return result, available_at

    def _empty_features(self) -> dict:
        return {
            "driver_career_races": None,
            "driver_career_wins": None,
            "driver_career_podiums": None,
            "driver_career_points": None,
            "driver_avg_finish_last_3": None,
            "driver_avg_finish_last_5": None,
            "driver_avg_quali_last_3": None,
            "driver_avg_quali_last_5": None,
            "driver_dnf_rate_last_10": None,
            "driver_podium_rate_last_10": None,
            "driver_position_gain_last_5": None,
            "driver_championship_position_current": None,
            "driver_points_current": None,
        }

    def _get_completed_races_before(
        self, as_of: datetime, max_season: int
    ) -> list[tuple[int, int]]:
        """Retourne liste (season, round) des courses terminées strictement avant as_of."""
        races = []
        for season in range(2018, max_season + 1):
            try:
                events = self._calendar.get_season_calendar(season)
                for event in events:
                    if event.end < as_of:
                        races.append((season, event.round))
            except Exception:
                continue
        return races

    @staticmethod
    def _points_from_position(row) -> float:
        pos = row.get("position")
        if pd.isna(pos):
            return 0.0
        pos = int(pos)
        points_map = {1: 25, 2: 18, 3: 15, 4: 12, 5: 10, 6: 8, 7: 6, 8: 4, 9: 2, 10: 1}
        return float(points_map.get(pos, 0))
