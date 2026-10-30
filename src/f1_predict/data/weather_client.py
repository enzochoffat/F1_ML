from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

import requests

from f1_predict.config.logging import get_logger
from f1_predict.config.settings import DataSettings, get_settings
from f1_predict.data.openf1_schemas import DataAvailability
from f1_predict.data.repository import RawDataRepository
from f1_predict.domain.race import RaceContext

if TYPE_CHECKING:
    pass

LOGGER = get_logger(__name__)

OPEN_METEO_BASE = "https://api.open-meteo.com/v1/forecast"

# Mapping circuit -> (lat, lon)
CIRCUIT_COORDS = {
    "Bahrain International Circuit": (26.0325, 50.5106),
    "Jeddah Corniche Circuit": (21.6319, 39.1044),
    "Albert Park Grand Prix Circuit": (-37.8497, 144.9683),
    "Baku City Circuit": (40.3725, 49.8533),
    "Miami International Autodrome": (25.9580, -80.2389),
    "Imola": (44.3439, 11.7167),
    "Monaco": (43.7347, 7.4206),
    "Circuit de Barcelona-Catalunya": (41.5700, 2.2611),
    "Circuit Gilles Villeneuve": (45.5000, -73.5500),
    "Red Bull Ring": (47.2197, 14.7647),
    "Silverstone Circuit": (52.0786, -1.0169),
    "Hungaroring": (47.5828, 19.2486),
    "Circuit de Spa-Francorchamps": (50.4372, 5.9714),
    "Circuit Zandvoort": (52.3881, 4.5469),
    "Monza": (45.6200, 9.2811),
    "Marina Bay Street Circuit": (1.2914, 103.8647),
    "Circuit of the Americas": (30.1328, -97.6411),
    "Autodromo Hermanos Rodriguez": (19.4042, -99.0907),
    "Interlagos": (-23.7036, -46.6997),
    "Las Vegas Strip Circuit": (36.1147, -115.1728),
    "Lusail International Circuit": (25.4900, 51.4500),
    "Yas Marina Circuit": (24.4672, 54.6031),
}


class WeatherClient:
    """Client météo Open-Meteo avec cache via RawDataRepository."""

    def __init__(
        self,
        raw_store: RawDataRepository | None = None,
        settings: DataSettings | None = None,
        timeout_seconds: float = 10.0,
    ) -> None:
        self._raw = raw_store
        self._settings = settings or get_settings().data
        self._timeout = timeout_seconds
        self._logger = LOGGER

    def get_forecast(
        self,
        race_context: RaceContext,
        as_of: datetime,
    ) -> dict:
        """
        Récupère la prévision météo pour le week-end de course.
        Returns dict avec: air_temp, track_temp, humidity, rain_prob, wind_speed, available
        """
        # Essayer cache d'abord
        if self._raw is not None:
            lat, lon = self._get_coords(race_context)
            doc = self._raw.load(
                source="weather",
                endpoint="forecast",
                params={
                    "lat": str(lat),
                    "lon": str(lon),
                    "start": race_context.start.date().isoformat(),
                    "end": race_context.end.date().isoformat(),
                },
                race_context=race_context,
                session_name=None,
            )
            if doc and doc.payload:
                cached = doc.payload[0]
                if cached.get("forecast_for") == race_context.race_id:
                    self._logger.info("weather.forecast.cache_hit", race_id=race_context.race_id)
                    return cached

        # Appel API Open-Meteo
        lat, lon = self._get_coords(race_context)
        start_date = race_context.start.date().isoformat()
        end_date = race_context.end.date().isoformat()

        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start_date,
            "end_date": end_date,
            "hourly": "temperature_2m,relative_humidity_2m,precipitation_probability,windspeed_10m",
            "timezone": "UTC",
        }

        try:
            resp = requests.get(
                OPEN_METEO_BASE,
                params=params,  # type: ignore[arg-type]
                timeout=self._timeout,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            self._logger.warning(
                "weather.forecast.api_failed",
                error=str(e),
                race_id=race_context.race_id,
            )
            return self._empty_forecast()

        # Agréger sur la période de course (moyenne journalière)
        hourly = data.get("hourly", {})
        temps = hourly.get("temperature_2m", [])
        humids = hourly.get("relative_humidity_2m", [])
        rain_probs = hourly.get("precipitation_probability", [])
        winds = hourly.get("windspeed_10m", [])

        if not temps:
            return self._empty_forecast()

        # Track temp ≈ air temp + 10-15°C (estimation)
        avg_air = sum(temps) / len(temps)
        avg_track = avg_air + 12.0
        avg_humid = sum(humids) / len(humids) if humids else None
        max_rain = max(rain_probs) if rain_probs else 0.0
        avg_wind = sum(winds) / len(winds) if winds else None

        result = {
            "air_temp": round(avg_air, 1),
            "track_temp": round(avg_track, 1),
            "humidity": round(avg_humid, 1) if avg_humid is not None else None,
            "rain_prob": round(max_rain / 100.0, 3),  # 0-1
            "wind_speed": round(avg_wind, 1) if avg_wind is not None else None,
            "available": True,
            "forecast_for": race_context.race_id,
            "retrieved_at": datetime.now(UTC).isoformat(),
        }

        # Cache
        if self._raw is not None:
            self._raw.save(
                source="weather",
                endpoint="forecast",
                params={
                    "lat": str(lat),
                    "lon": str(lon),
                    "start": start_date,
                    "end": end_date,
                },
                payload=[result],
                race_context=race_context,
                session_name=None,
                availability=DataAvailability.AVAILABLE,
                format="json",
            )

        return result

    def get_historical_weather(
        self,
        race_context: RaceContext,
        session_name: str,
    ) -> list[dict]:
        """Météo historique pour une session (depuis FastF1 ou cache)."""
        if self._raw is not None:
            doc = self._raw.load(
                source="fastf1",
                endpoint="weather",
                params={"session": session_name},
                race_context=race_context,
                session_name=session_name,
            )
            if doc and doc.payload:
                return doc.payload
        return []

    def _get_coords(self, race_context: RaceContext) -> tuple[float, float]:
        return CIRCUIT_COORDS.get(race_context.circuit, (0.0, 0.0))

    def _empty_forecast(self) -> dict:
        return {
            "air_temp": None,
            "track_temp": None,
            "humidity": None,
            "rain_prob": None,
            "wind_speed": None,
            "available": False,
            "forecast_for": None,
            "retrieved_at": datetime.now(UTC).isoformat(),
        }
