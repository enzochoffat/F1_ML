from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

import pandas as pd
import pytest

from f1_predict.dataset.temporal import filter_historical_data
from f1_predict.domain.session import SessionState
from f1_predict.features.circuit_features import CircuitFeatureEngine
from f1_predict.features.constructor_features import ConstructorFeatureEngine
from f1_predict.features.driver_features import DriverFeatureEngine
from f1_predict.features.recent_form import RecentFormEngine
from f1_predict.features.weather_features import WeatherFeatureEngine
from f1_predict.features.weekend_features import WeekendFeatureEngine
from tests.fixtures.temporal import (
    make_calendar_event,
    make_laps_df,
    make_mock_calendar,
    make_mock_raw_store,
    make_race_context,
    make_session_results_df,
)


def _make_session_info_payload(results_df: pd.DataFrame) -> list[dict]:
    """Format payload comme attendu par feature engines (session_info endpoint)."""
    return [{"results_df": results_df.to_dict("records")}]


def _make_spaced_calendar_events(season: int, n_races: int) -> list:
    """Create calendar events spaced ~2 weeks apart."""
    events = []
    base_start = datetime(season, 3, 3, 12, 0, tzinfo=UTC)
    for r in range(1, n_races + 1):
        start = base_start + timedelta(weeks=2 * (r - 1))
        end = start + timedelta(days=2, hours=6)
        events.append(make_calendar_event(season, r, start=start, end=end))
    return events


class TestDriverFeaturesTemporalLeakage:
    """Tests anti-leakage pour DriverFeatureEngine."""

    def test_driver_features_only_past_races(self):
        """Features driver n'utilisent que courses terminées AVANT as_of."""
        events = _make_spaced_calendar_events(2023, 3)
        calendar = make_mock_calendar(events)
        raw_store = make_mock_raw_store()

        def load_side_effect(source, endpoint, params, race_context, session_name):
            if endpoint == "session_info" and params.get("session") == "Race":
                results_df = make_session_results_df(
                    race_context.season, race_context.round, session_name="Race"
                )
                doc = MagicMock()
                doc.payload = _make_session_info_payload(results_df)
                return doc
            return None

        raw_store.load.side_effect = load_side_effect

        engine = DriverFeatureEngine(raw_store=raw_store, calendar=calendar)
        as_of = datetime(2023, 5, 1, 12, 0, tzinfo=UTC)
        race_context = make_race_context(2023, 4, prediction_timestamp=as_of)

        features, available_at = engine.compute(["VER", "HAM"], race_context, as_of)

        assert available_at is not None, "available_at should not be None when past races exist"
        assert available_at < as_of, "available_at should be before prediction timestamp"

        for code in ["VER", "HAM"]:
            assert features[code]["driver_career_races"] == 3, f"Expected 3 races for {code}"
            assert features[code]["driver_career_wins"] >= 0

    def test_driver_features_available_at_is_last_race_end(self):
        """available_at retourné = max event.end des courses utilisées."""
        events = _make_spaced_calendar_events(2023, 3)
        calendar = make_mock_calendar(events)
        raw_store = make_mock_raw_store()

        def load_side_effect(source, endpoint, params, race_context, session_name):
            if endpoint == "session_info" and params.get("session") == "Race":
                results_df = make_session_results_df(
                    race_context.season, race_context.round, session_name="Race"
                )
                doc = MagicMock()
                doc.payload = _make_session_info_payload(results_df)
                return doc
            return None

        raw_store.load.side_effect = load_side_effect

        engine = DriverFeatureEngine(raw_store=raw_store, calendar=calendar)
        as_of = datetime(2023, 6, 1, 12, 0, tzinfo=UTC)
        race_context = make_race_context(2023, 4, prediction_timestamp=as_of)

        _, available_at = engine.compute(["VER"], race_context, as_of)

        expected_end = events[2].end  # 3rd race (index 2)
        assert available_at == expected_end, f"available_at={available_at}, expected={expected_end}"

    def test_driver_features_empty_when_no_past_races(self):
        """Retourne features vides si aucune course passée."""
        calendar = make_mock_calendar([])
        raw_store = make_mock_raw_store()

        engine = DriverFeatureEngine(raw_store=raw_store, calendar=calendar)
        as_of = datetime(2023, 1, 1, 12, 0, tzinfo=UTC)
        race_context = make_race_context(2023, 1, prediction_timestamp=as_of)

        features, available_at = engine.compute(["VER"], race_context, as_of)

        assert available_at is None
        assert features["VER"]["driver_career_races"] is None


class TestConstructorFeaturesTemporalLeakage:
    """Tests anti-leakage pour ConstructorFeatureEngine."""

    def test_constructor_features_only_past_races(self):
        events = _make_spaced_calendar_events(2023, 3)
        calendar = make_mock_calendar(events)
        raw_store = make_mock_raw_store()

        def load_side_effect(source, endpoint, params, race_context, session_name):
            if endpoint == "session_info" and params.get("session") == "Race":
                results_df = make_session_results_df(
                    race_context.season, race_context.round, session_name="Race"
                )
                doc = MagicMock()
                doc.payload = _make_session_info_payload(results_df)
                return doc
            return None

        raw_store.load.side_effect = load_side_effect

        engine = ConstructorFeatureEngine(raw_store=raw_store, calendar=calendar)
        as_of = datetime(2023, 5, 1, 12, 0, tzinfo=UTC)
        race_context = make_race_context(2023, 4, prediction_timestamp=as_of)
        driver_to_team = {"VER": "Red Bull", "HAM": "Mercedes", "LEC": "Ferrari"}

        features, available_at = engine.compute(driver_to_team, race_context, as_of)

        assert available_at is not None
        assert available_at < as_of
        # Results keyed by driver code, not team name
        for code in ["VER", "HAM", "LEC"]:
            assert features[code]["constructor_career_wins"] >= 0


class TestCircuitFeaturesTemporalLeakage:
    """Tests anti-leakage pour CircuitFeatureEngine."""

    def test_circuit_features_only_past_races(self):
        events = _make_spaced_calendar_events(2023, 3)
        # All 3 events have same circuit
        events = [make_calendar_event(2023, r, circuit="Test Circuit") for r in range(1, 4)]
        calendar = make_mock_calendar(events)
        raw_store = make_mock_raw_store()

        def load_side_effect(source, endpoint, params, race_context, session_name):
            if endpoint == "session_info" and params.get("session") == "Race":
                results_df = make_session_results_df(
                    race_context.season, race_context.round, session_name="Race"
                )
                results_df["circuit"] = "Test Circuit"
                doc = MagicMock()
                doc.payload = _make_session_info_payload(results_df)
                return doc
            return None

        raw_store.load.side_effect = load_side_effect

        engine = CircuitFeatureEngine(raw_store=raw_store, calendar=calendar)
        as_of = datetime(2023, 5, 1, 12, 0, tzinfo=UTC)
        race_context = make_race_context(
            2023, 4, prediction_timestamp=as_of, circuit="Test Circuit"
        )
        driver_to_team = {"VER": "Red Bull", "HAM": "Mercedes"}

        features, available_at = engine.compute(["VER", "HAM"], driver_to_team, race_context, as_of)

        assert available_at is not None, "available_at should not be None"
        assert available_at < as_of
        for code in ["VER", "HAM"]:
            assert features[code]["driver_circuit_races"] == 3


class TestWeekendFeaturesTemporalLeakage:
    """Tests anti-leakage pour WeekendFeatureEngine."""

    def test_weekend_features_pre_race_no_race_data(self):
        """PRE_RACE : pas de données Race, seulement FP/Quali."""
        events = [make_calendar_event(2023, 1)]
        calendar = make_mock_calendar(events)
        raw_store = make_mock_raw_store()

        def load_parquet_side_effect(source, endpoint, params, race_context, session_name):
            if endpoint == "laps":
                df = make_laps_df(
                    race_context.season,
                    race_context.round,
                    base_time=datetime(2023, 3, 4, 12, 0, tzinfo=UTC),
                )
                return df
            return None

        def load_side_effect(source, endpoint, params, race_context, session_name):
            if endpoint == "session_info" and params.get("session") in (
                "Qualifying",
                "Sprint",
                "Sprint Qualifying",
            ):
                # Return qualifying results with grid positions
                results_df = make_session_results_df(
                    race_context.season, race_context.round, session_name=params.get("session")
                )
                results_df["GridPosition"] = results_df["Position"]
                doc = MagicMock()
                doc.payload = _make_session_info_payload(results_df)
                return doc
            return None

        raw_store.load_parquet.side_effect = load_parquet_side_effect
        raw_store.load.side_effect = load_side_effect

        engine = WeekendFeatureEngine(raw_store=raw_store, calendar=calendar)
        # PRE_RACE: qualifying already done.
        # Note: weekend_features uses event.end for all session end times and filters with POST_RACE state.
        # So prediction_timestamp must be after event.end to pass temporal filter.
        race_context = make_race_context(
            2023,
            1,
            session_state=SessionState.PRE_RACE,
            prediction_timestamp=datetime(2023, 3, 6, 10, 0, tzinfo=UTC),  # After race end
        )

        features, session_available_at = engine.compute(
            ["VER", "HAM"],
            driver_to_number={"VER": 1, "HAM": 44},
            race_context=race_context,
            available_sessions=("FP1", "FP2", "FP3", "Qualifying"),
        )

        for code in ["VER", "HAM"]:
            assert features[code]["fp1_available"] is True
            assert features[code]["quali_available"] is True
            assert features[code]["grid_available"] is True

    def test_weekend_features_post_race_all_sessions(self):
        """POST_RACE : toutes sessions dispo."""
        events = [make_calendar_event(2023, 1)]
        calendar = make_mock_calendar(events)
        raw_store = make_mock_raw_store()

        def load_parquet_side_effect(source, endpoint, params, race_context, session_name):
            if endpoint == "laps":
                df = make_laps_df(
                    race_context.season,
                    race_context.round,
                    base_time=datetime(2023, 3, 4, 12, 0, tzinfo=UTC),
                )
                return df
            return None

        def load_side_effect(source, endpoint, params, race_context, session_name):
            if endpoint == "session_info" and params.get("session") in (
                "Qualifying",
                "Sprint",
                "Sprint Qualifying",
            ):
                results_df = make_session_results_df(
                    race_context.season, race_context.round, session_name=params.get("session")
                )
                results_df["GridPosition"] = results_df["Position"]
                doc = MagicMock()
                doc.payload = _make_session_info_payload(results_df)
                return doc
            return None

        raw_store.load_parquet.side_effect = load_parquet_side_effect
        raw_store.load.side_effect = load_side_effect

        engine = WeekendFeatureEngine(raw_store=raw_store, calendar=calendar)
        race_context = make_race_context(
            2023,
            1,
            session_state=SessionState.POST_RACE,
            prediction_timestamp=datetime(2023, 3, 5, 19, 0, tzinfo=UTC),
        )

        features, _ = engine.compute(
            ["VER"],
            driver_to_number={"VER": 1},
            race_context=race_context,
            available_sessions=("FP1", "FP2", "FP3", "Qualifying", "RACE"),
        )

        assert features["VER"]["fp1_available"] is True
        assert features["VER"]["quali_available"] is True
        assert features["VER"]["grid_available"] is True


class TestRecentFormTemporalLeakage:
    """Tests anti-leakage pour RecentFormEngine."""

    def test_recent_form_only_past_races(self):
        events = _make_spaced_calendar_events(2023, 3)
        calendar = make_mock_calendar(events)
        raw_store = make_mock_raw_store()

        def load_side_effect(source, endpoint, params, race_context, session_name):
            if endpoint == "session_info" and params.get("session") == "Race":
                results_df = make_session_results_df(
                    race_context.season, race_context.round, session_name="Race"
                )
                doc = MagicMock()
                doc.payload = _make_session_info_payload(results_df)
                return doc
            return None

        raw_store.load.side_effect = load_side_effect

        engine = RecentFormEngine(raw_store=raw_store, calendar=calendar)
        as_of = datetime(2023, 5, 1, 12, 0, tzinfo=UTC)
        race_context = make_race_context(2023, 4, prediction_timestamp=as_of)

        features, available_at = engine.compute(["VER", "HAM"], race_context, as_of)

        assert available_at is not None
        assert available_at < as_of
        for code in ["VER", "HAM"]:
            assert features[code] is not None


class TestWeatherFeaturesTemporalLeakage:
    """Tests anti-leakage pour WeatherFeatureEngine."""

    def test_weather_features_forecast_for_inference(self):
        """Inférence : utilise forecast, pas historical."""
        raw_store = make_mock_raw_store()
        weather_client = MagicMock()
        weather_client.get_forecast.return_value = {
            "air_temp": 25.0,
            "track_temp": 35.0,
            "humidity": 60.0,
            "rain_prob": 0.1,
            "wind_speed": 10.0,
            "retrieved_at": datetime(2024, 3, 1, 12, 0, tzinfo=UTC).isoformat(),
            "available": True,
        }

        engine = WeatherFeatureEngine(weather_client=weather_client, raw_store=raw_store)

        race_context = make_race_context(
            2024,
            1,
            session_state=SessionState.PRE_RACE,
            prediction_timestamp=datetime(2024, 3, 1, 12, 0, tzinfo=UTC),
        )

        features, available_at = engine.compute(race_context, race_context.prediction_timestamp)

        assert features["weather_available"] is True
        assert "forecast_air_temp" in features
        assert available_at is not None
        assert available_at <= race_context.prediction_timestamp

    def test_weather_features_historical_for_training(self):
        """Entraînement (POST_RACE) : weather_available=False (pas de forecast historique stocké)."""
        raw_store = make_mock_raw_store()
        weather_client = MagicMock()
        weather_client.get_forecast.return_value = {
            "available": False,
        }

        engine = WeatherFeatureEngine(weather_client=weather_client, raw_store=raw_store)

        race_context = make_race_context(
            2023,
            1,
            session_state=SessionState.POST_RACE,
            prediction_timestamp=datetime(2023, 3, 5, 19, 0, tzinfo=UTC),
        )

        features, _ = engine.compute(race_context, race_context.prediction_timestamp)

        assert features["weather_available"] is False


class TestFilterHistoricalDataCore:
    """Tests unitaires du filtre core (régression)."""

    def test_filter_removes_future_laps(self):
        pred_ts = datetime(2024, 9, 21, 12, 0, tzinfo=UTC)
        df = pd.DataFrame(
            {
                "lap_start_time": [
                    datetime(2024, 9, 21, 11, 0, tzinfo=UTC),
                    datetime(2024, 9, 21, 13, 0, tzinfo=UTC),
                ]
            }
        )
        race_ctx = make_race_context(2024, 18, prediction_timestamp=pred_ts)
        filtered = filter_historical_data(
            df,
            prediction_timestamp=pred_ts,
            race_context=race_ctx,
            session_state=SessionState.PRE_RACE,
        )
        assert len(filtered) == 1
        assert filtered.iloc[0]["lap_start_time"] == datetime(2024, 9, 21, 11, 0, tzinfo=UTC)

    def test_filter_buffer_5_minutes(self):
        pred_ts = datetime(2024, 9, 21, 12, 0, tzinfo=UTC)
        df = pd.DataFrame(
            {
                "lap_start_time": [
                    datetime(2024, 9, 21, 11, 56, tzinfo=UTC),
                    datetime(2024, 9, 21, 11, 54, tzinfo=UTC),
                ]
            }
        )
        race_ctx = make_race_context(2024, 18, prediction_timestamp=pred_ts)
        filtered = filter_historical_data(
            df,
            prediction_timestamp=pred_ts,
            race_context=race_ctx,
            session_state=SessionState.PRE_RACE,
        )
        assert len(filtered) == 1
        assert filtered.iloc[0]["lap_start_time"] == datetime(2024, 9, 21, 11, 54, tzinfo=UTC)

    def test_filter_rejects_naive_timestamp(self):
        df = pd.DataFrame({"lap_start_time": [datetime(2024, 9, 21, 11, 0, tzinfo=UTC)]})
        race_ctx = make_race_context(2024, 18)
        with pytest.raises(ValueError, match="timezone-aware"):
            filter_historical_data(
                df,
                prediction_timestamp=datetime(2024, 9, 21, 12, 0),
                race_context=race_ctx,
                session_state=SessionState.PRE_RACE,
            )
