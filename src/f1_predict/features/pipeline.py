from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from f1_predict.config.logging import get_logger
from f1_predict.config.settings import DataSettings, get_settings
from f1_predict.data.calendar import RaceCalendar
from f1_predict.data.fastf1_client import FastF1Client
from f1_predict.data.openf1_client import OpenF1Client
from f1_predict.data.repository import RawDataRepository
from f1_predict.domain.race import RaceContext
from f1_predict.domain.session import SessionState
from f1_predict.features.circuit_features import CircuitFeatureEngine
from f1_predict.features.constructor_features import ConstructorFeatureEngine
from f1_predict.features.driver_features import DriverFeatureEngine
from f1_predict.features.recent_form import RecentFormEngine
from f1_predict.features.weather_features import WeatherFeatureEngine
from f1_predict.features.weekend_features import WeekendFeatureEngine

if TYPE_CHECKING:
    from f1_predict.data.weather_client import WeatherClient

LOGGER = get_logger(__name__)


class FeaturePipeline:
    """Pipeline centralisé de feature engineering (FE-001 à FE-007)."""

    def __init__(
        self,
        fastf1_client: FastF1Client,
        openf1_client: OpenF1Client,
        raw_store: RawDataRepository,
        weather_client: WeatherClient,
        calendar: RaceCalendar,
        settings: DataSettings | None = None,
    ) -> None:
        self._fastf1 = fastf1_client
        self._openf1 = openf1_client
        self._raw = raw_store
        self._weather = weather_client
        self._calendar = calendar
        self._settings = settings or get_settings().data
        self._logger = LOGGER

        # Sub-engines
        self._driver_engine = DriverFeatureEngine(raw_store, calendar, fastf1_client)
        self._constructor_engine = ConstructorFeatureEngine(raw_store, calendar, fastf1_client)
        self._circuit_engine = CircuitFeatureEngine(raw_store, calendar, fastf1_client)
        self._weekend_engine = WeekendFeatureEngine(raw_store, calendar, fastf1_client)
        self._weather_engine = WeatherFeatureEngine(weather_client, raw_store)
        self._recent_form_engine = RecentFormEngine(raw_store, calendar, fastf1_client)

    # ------------------------------------------------------------------
    # FE-001 : Driver features
    # ------------------------------------------------------------------
    def compute_driver_features(
        self,
        drivers: list[dict],
        race_context: RaceContext,
        as_of: datetime,
    ) -> tuple[dict[str, dict], datetime | None]:
        driver_codes = [d.get("name_acronym", "").upper()[:3] for d in drivers]
        driver_codes = [c for c in driver_codes if len(c) == 3]
        return self._driver_engine.compute(driver_codes, race_context, as_of)

    # ------------------------------------------------------------------
    # FE-002 : Constructor features
    # ------------------------------------------------------------------
    def compute_constructor_features(
        self,
        drivers: list[dict],
        race_context: RaceContext,
        as_of: datetime,
    ) -> tuple[dict[str, dict], datetime | None]:
        driver_to_team = {
            d.get("name_acronym", "").upper()[:3]: d.get("team_name", "") for d in drivers
        }
        driver_to_team = {k: v for k, v in driver_to_team.items() if len(k) == 3}
        return self._constructor_engine.compute(driver_to_team, race_context, as_of)

    # ------------------------------------------------------------------
    # FE-003 : Circuit features
    # ------------------------------------------------------------------
    def compute_circuit_features(
        self,
        drivers: list[dict],
        race_context: RaceContext,
        as_of: datetime,
    ) -> tuple[dict[str, dict], datetime | None]:
        driver_codes = [d.get("name_acronym", "").upper()[:3] for d in drivers]
        driver_codes = [c for c in driver_codes if len(c) == 3]
        driver_to_team = {
            d.get("name_acronym", "").upper()[:3]: d.get("team_name", "") for d in drivers
        }
        driver_to_team = {k: v for k, v in driver_to_team.items() if len(k) == 3}
        return self._circuit_engine.compute(driver_codes, driver_to_team, race_context, as_of)

    # ------------------------------------------------------------------
    # FE-004 : Recent form (EWMA)
    # ------------------------------------------------------------------
    def compute_recent_form(
        self,
        drivers: list[dict],
        race_context: RaceContext,
        as_of: datetime,
    ) -> tuple[dict[str, dict], datetime | None]:
        driver_codes = [d.get("name_acronym", "").upper()[:3] for d in drivers]
        driver_codes = [c for c in driver_codes if len(c) == 3]
        ewma_values, available_at = self._recent_form_engine.compute(
            driver_codes, race_context, as_of
        )
        return {
            code: {"driver_recent_form_ewma": val} for code, val in ewma_values.items()
        }, available_at

    # ------------------------------------------------------------------
    # FE-005 : Weekend features
    # ------------------------------------------------------------------
    def compute_weekend_features(
        self,
        drivers: list[dict],
        race_context: RaceContext,
        available_sessions: tuple[str, ...],
    ) -> tuple[dict[str, dict], dict[str, datetime]]:
        driver_codes = [d.get("name_acronym", "").upper()[:3] for d in drivers]
        driver_codes = [c for c in driver_codes if len(c) == 3]
        driver_to_number: dict[str, int | None] = {
            d.get("name_acronym", "").upper()[:3]: d.get("driver_number") for d in drivers
        }
        driver_to_number = {k: v for k, v in driver_to_number.items() if len(k) == 3}
        return self._weekend_engine.compute(
            driver_codes, driver_to_number, race_context, available_sessions
        )

    # ------------------------------------------------------------------
    # FE-006 : Weather features
    # ------------------------------------------------------------------
    def compute_weather_features(
        self,
        race_context: RaceContext,
        as_of: datetime,
    ) -> tuple[dict, datetime | None]:
        return self._weather_engine.compute(race_context, as_of)

    # ------------------------------------------------------------------
    # FE-007 : Missing strategy (appliqué dans chaque engine)
    # ------------------------------------------------------------------
    def _apply_missing_strategy(
        self,
        feature_name: str,
        session_state: SessionState,
        value,
    ):
        """
        Applique la stratégie de missing selon FE-007.
        Retourne (value, available_flag).
        """
        weekend_features = {
            "fp1_best_lap",
            "fp2_best_lap",
            "fp3_best_lap",
            "quali_position",
            "quali_gap_to_pole",
            "sprint_position",
            "sprint_grid_position",
            "sprint_points",
            "sprint_fastest_lap",
            "grid_position",
        }
        weather_features = {
            "forecast_air_temp",
            "forecast_track_temp",
            "forecast_humidity",
            "forecast_rain_prob",
            "forecast_wind_speed",
        }

        if feature_name in weekend_features:
            return value, value is not None

        if feature_name in weather_features:
            return value, value is not None

        # Features statiques (driver/constructor/circuit) : None si pas d'historique
        return value, value is not None
