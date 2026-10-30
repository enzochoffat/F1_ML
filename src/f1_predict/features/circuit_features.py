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


class CircuitFeatureEngine:
    """Calcul des features circuit (FE-003)."""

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
        driver_to_team: dict[str, str],
        race_context: RaceContext,
        as_of: datetime,
    ) -> tuple[dict[str, dict], datetime | None]:
        """Historique pilote/constructeur sur CE circuit spécifique.
        Retourne (features_dict, available_at) où available_at est le timestamp
        de la dernière course sur ce circuit utilisée pour calculer les features.
        """
        result: dict[str, dict] = {code: self._empty_features() for code in driver_codes}

        circuit_name = race_context.circuit
        historical_races = self._get_races_at_circuit(circuit_name, race_context.season, as_of)
        if not historical_races:
            return result, None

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
                    prediction_timestamp=event.end,
                )
                race_end_times.append(event.end)
            except Exception:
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
        df["team_name"] = df["TeamName"].fillna("")
        df["position"] = pd.to_numeric(df["Position"], errors="coerce")

        # Trier par date
        df = df.sort_values(["season", "round"])

        # Appliquer filtre anti-leakage (DS-004)
        df = filter_historical_data(
            df,
            prediction_timestamp=as_of,
            race_context=race_context,
            session_state=SessionState.POST_RACE,
            timestamp_columns={"session_result": "date"},
        )

        for code in result:
            team = driver_to_team.get(code, "")
            driver_df = df[df["driver_code"] == code]
            team_df = df[df["team_name"] == team]

            driver_positions = driver_df["position"].dropna()
            team_positions = team_df["position"].dropna()

            result[code]["driver_circuit_avg_finish"] = (
                float(driver_positions.mean()) if not driver_positions.empty else None
            )
            result[code]["driver_circuit_races"] = int(len(driver_df))
            result[code]["driver_circuit_podiums"] = int((driver_df["position"] <= 3).sum())
            result[code]["constructor_circuit_avg_finish"] = (
                float(team_positions.mean()) if not team_positions.empty else None
            )
            result[code]["constructor_circuit_races"] = int(len(team_df))

        available_at = max(race_end_times) if race_end_times else None

        return result, available_at

    def _empty_features(self) -> dict:
        return {
            "driver_circuit_avg_finish": None,
            "driver_circuit_races": None,
            "driver_circuit_podiums": None,
            "constructor_circuit_avg_finish": None,
            "constructor_circuit_races": None,
        }

    def _get_races_at_circuit(
        self, circuit: str, max_season: int, as_of: datetime
    ) -> list[tuple[int, int]]:
        races = []
        for season in range(2018, max_season + 1):
            try:
                events = self._calendar.get_season_calendar(season)
                for event in events:
                    if event.circuit == circuit and event.end < as_of:
                        races.append((season, event.round))
            except Exception:
                continue
        return races
