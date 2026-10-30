from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

from f1_predict.config.logging import get_logger
from f1_predict.data.repository import RawDataRepository
from f1_predict.domain.race import RaceContext

if TYPE_CHECKING:
    from f1_predict.data.weather_client import WeatherClient

LOGGER = get_logger(__name__)


class WeatherFeatureEngine:
    """Calcul des features météo (FE-006)."""

    def __init__(
        self,
        weather_client: WeatherClient,
        raw_store: RawDataRepository | None = None,
    ) -> None:
        self._weather = weather_client
        self._raw = raw_store
        self._logger = LOGGER

    def compute(
        self,
        race_context: RaceContext,
        as_of: datetime,
    ) -> tuple[dict, datetime | None]:
        """Météo forecast + historical (délégation à WeatherClient).
        Retourne (features_dict, available_at) où available_at = retrieved_at du forecast.
        """
        forecast = self._weather.get_forecast(race_context, as_of)

        # Parse retrieved_at from forecast
        available_at = None
        retrieved_at_str = forecast.get("retrieved_at")
        if retrieved_at_str:
            try:
                available_at = datetime.fromisoformat(retrieved_at_str)
                if available_at.tzinfo is None:
                    available_at = available_at.replace(tzinfo=UTC)
            except Exception:
                available_at = datetime.now(UTC)

        return {
            "forecast_air_temp": forecast.get("air_temp"),
            "forecast_track_temp": forecast.get("track_temp"),
            "forecast_humidity": forecast.get("humidity"),
            "forecast_rain_prob": forecast.get("rain_prob"),
            "forecast_wind_speed": forecast.get("wind_speed"),
            "weather_available": forecast.get("available", False),
        }, available_at
