from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import MagicMock

import pytest

from f1_predict.dataset.builder import DatasetBuilder
from f1_predict.domain.session import SessionState
from tests.fixtures.temporal import (
    make_mock_calendar,
    make_mock_raw_store,
    make_race_context,
)


class TestInferenceTemporalLeakage:
    """Tests anti-leakage pour l'inférence temps réel (build_inference)."""

    @pytest.fixture
    def mock_builder(self):
        """Crée un DatasetBuilder mocké pour inférence."""
        settings = MagicMock()
        settings.processed_dir = "/tmp/test_processed"
        settings.raw_dir = "/tmp/test_raw"
        settings.cache_dir = "/tmp/test_cache"
        settings.season = 2024

        calendar = make_mock_calendar()
        raw_store = make_mock_raw_store()

        # Mock raw_store.load for drivers endpoint (FP1)
        def load_side_effect(source, endpoint, params, race_context, session_name):
            if endpoint == "drivers" and params.get("session") == "FP1":
                doc = MagicMock()
                doc.payload = [
                    {
                        "driver_number": 1,
                        "broadcast_name": "VERSTAPPEN",
                        "abbreviation": "VER",
                        "name_acronym": "VER",
                        "team_name": "Red Bull",
                    },
                    {
                        "driver_number": 44,
                        "broadcast_name": "HAMILTON",
                        "abbreviation": "HAM",
                        "name_acronym": "HAM",
                        "team_name": "Mercedes",
                    },
                    {
                        "driver_number": 16,
                        "broadcast_name": "LECLERC",
                        "abbreviation": "LEC",
                        "name_acronym": "LEC",
                        "team_name": "Ferrari",
                    },
                ]
                return doc
            return None

        raw_store.load.side_effect = load_side_effect

        fastf1_client = MagicMock()
        fastf1_client.get_session.return_value = MagicMock(
            drivers=[],
            laps=[],
            weather_data=[],
        )

        openf1_client = MagicMock()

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

        # Mock feature pipeline with individual compute methods
        feature_pipeline = MagicMock()

        # Common available_at timestamps (all before prediction)
        hist_available_at = datetime(2023, 11, 26, 18, 0, tzinfo=UTC)
        weekend_available_at = {
            "FP1": datetime(2024, 3, 1, 12, 0, tzinfo=UTC),
            "FP2": datetime(2024, 3, 1, 15, 0, tzinfo=UTC),
            "FP3": datetime(2024, 3, 2, 10, 0, tzinfo=UTC),
            "Qualifying": datetime(2024, 3, 2, 14, 0, tzinfo=UTC),
        }
        weather_available_at = datetime(2024, 3, 1, 10, 0, tzinfo=UTC)

        # Driver features per driver
        def compute_driver_features(drivers, race_context, as_of):
            result = {}
            for d in drivers:
                code = d.get("name_acronym") or d.get("broadcast_name", "")[:3].upper()
                if len(code) == 3:
                    result[code] = {
                        "driver_career_races": 100,
                        "driver_career_wins": 10,
                        "driver_career_podiums": 30,
                        "driver_career_points": 500.0,
                        "driver_avg_finish_last_3": 5.0,
                        "driver_avg_finish_last_5": 6.0,
                        "driver_avg_quali_last_3": None,
                        "driver_avg_quali_last_5": None,
                        "driver_dnf_rate_last_10": 0.1,
                        "driver_podium_rate_last_10": 0.3,
                        "driver_position_gain_last_5": None,
                        "driver_recent_form_ewma": 0.5,
                        "driver_championship_position_current": 1,
                        "driver_points_current": 100.0,
                    }
            return result, hist_available_at

        # Constructor features per driver
        def compute_constructor_features(drivers, race_context, as_of):
            result = {}
            for d in drivers:
                code = d.get("name_acronym") or d.get("broadcast_name", "")[:3].upper()
                if len(code) == 3:
                    result[code] = {
                        "constructor_career_wins": 50,
                        "constructor_career_podiums": 100,
                        "constructor_avg_finish_last_3": 4.0,
                        "constructor_avg_finish_last_5": 5.0,
                        "constructor_avg_quali_last_5": None,
                        "constructor_dnf_rate_last_10": 0.05,
                        "constructor_championship_position_current": 1,
                        "constructor_points_current": 200.0,
                    }
            return result, hist_available_at

        # Circuit features per driver
        def compute_circuit_features(drivers, race_context, as_of):
            result = {}
            for d in drivers:
                code = d.get("name_acronym") or d.get("broadcast_name", "")[:3].upper()
                if len(code) == 3:
                    result[code] = {
                        "driver_circuit_avg_finish": 3.0,
                        "driver_circuit_races": 5,
                        "driver_circuit_podiums": 2,
                        "constructor_circuit_avg_finish": 2.0,
                        "constructor_circuit_races": 10,
                    }
            return result, hist_available_at

        # Weekend features per driver
        def compute_weekend_features(drivers, race_context, available_sessions):
            result = {}
            for d in drivers:
                code = d.get("name_acronym") or d.get("broadcast_name", "")[:3].upper()
                if len(code) == 3:
                    result[code] = {
                        "fp1_best_lap": 90.0,
                        "fp1_available": "FP1" in available_sessions,
                        "fp2_best_lap": 89.0,
                        "fp2_available": "FP2" in available_sessions,
                        "fp3_best_lap": 88.0,
                        "fp3_available": "FP3" in available_sessions,
                        "quali_position": 1,
                        "quali_available": "Qualifying" in available_sessions,
                        "quali_gap_to_pole": 0.0,
                        "sprint_position": None,
                        "sprint_available": False,
                        "sprint_grid_position": None,
                        "sprint_points": None,
                        "sprint_fastest_lap": None,
                        "grid_position": 1,
                        "grid_available": "Qualifying" in available_sessions,
                    }
            return result, weekend_available_at

        # Weather features
        def compute_weather_features(race_context, as_of):
            return {
                "forecast_air_temp": 25.0,
                "forecast_track_temp": 35.0,
                "forecast_humidity": 60.0,
                "forecast_rain_prob": 0.1,
                "forecast_wind_speed": 10.0,
                "weather_available": True,
            }, weather_available_at

        # Recent form
        def compute_recent_form(drivers, race_context, as_of):
            result = {}
            for d in drivers:
                code = d.get("name_acronym") or d.get("broadcast_name", "")[:3].upper()
                if len(code) == 3:
                    result[code] = {
                        "driver_recent_form_ewma": 0.5,
                    }
            return result, hist_available_at

        feature_pipeline.compute_driver_features.side_effect = compute_driver_features
        feature_pipeline.compute_constructor_features.side_effect = compute_constructor_features
        feature_pipeline.compute_circuit_features.side_effect = compute_circuit_features
        feature_pipeline.compute_weekend_features.side_effect = compute_weekend_features
        feature_pipeline.compute_weather_features.side_effect = compute_weather_features
        feature_pipeline.compute_recent_form.side_effect = compute_recent_form

        builder = DatasetBuilder(
            calendar=calendar,
            fastf1_client=fastf1_client,
            openf1_client=openf1_client,
            weather_client=weather_client,
            feature_pipeline=feature_pipeline,
            raw_store=raw_store,
            settings=settings,
        )
        return builder

    def test_inference_no_target_leakage(self, mock_builder):
        """build_inference pour prochain GP → targets tous None."""
        race_context = make_race_context(
            2024,
            1,
            session_state=SessionState.PRE_WEEKEND,
            prediction_timestamp=datetime(2024, 3, 1, 12, 0, tzinfo=UTC),
        )

        rows = mock_builder.build_inference(race_context)

        assert len(rows) > 0
        for row in rows:
            assert row.finishing_position is None
            assert row.dnf is None
            assert row.dns is None
            assert row.dsq is None
            assert row.podium is None
            assert row.top5 is None
            assert row.winner is None

    def test_inference_weekend_features_only_available(self, mock_builder):
        """Selon current_state : seules sessions passées ont features non-null."""
        # PRE_RACE: Qualifying done (Saturday 16:00), Race Sunday
        # prediction_timestamp = Sunday morning (after quali, before race)
        race_context = make_race_context(
            2024,
            1,
            session_state=SessionState.PRE_RACE,
            prediction_timestamp=datetime(2024, 3, 3, 10, 0, tzinfo=UTC),  # Sunday 10:00
        )

        rows = mock_builder.build_inference(race_context)

        for row in rows:
            assert row.fp1_available is True
            assert row.fp2_available is True
            assert row.fp3_available is True
            assert row.quali_available is True
            assert row.grid_available is True
            assert row.sprint_available is False

    def test_inference_available_at_before_prediction(self, mock_builder):
        """Tous *_available_at < prediction_timestamp."""
        # Use Sunday morning for PRE_RACE (after quali Saturday, before race Sunday)
        race_context = make_race_context(
            2024,
            1,
            session_state=SessionState.PRE_RACE,
            prediction_timestamp=datetime(2024, 3, 3, 10, 0, tzinfo=UTC),
        )

        rows = mock_builder.build_inference(race_context)

        for row in rows:
            pred_ts = row.prediction_timestamp
            assert row.driver_features_available_at is not None
            assert row.driver_features_available_at < pred_ts
            assert row.constructor_features_available_at < pred_ts
            assert row.circuit_features_available_at < pred_ts
            assert row.weather_features_available_at is not None
            assert row.weather_features_available_at < pred_ts
            assert row.recent_form_available_at < pred_ts
            assert row.target_available_at is None

            for session_name, ts in row.weekend_features_available_at.items():
                if ts is not None:
                    assert ts < pred_ts, f"{session_name} available_at={ts} not < pred_ts={pred_ts}"

    def test_inference_driver_features_use_historical_only(self, mock_builder):
        """Features driver basées sur saisons passées uniquement."""
        race_context = make_race_context(
            2024,
            1,
            session_state=SessionState.PRE_WEEKEND,
            prediction_timestamp=datetime(2024, 3, 1, 12, 0, tzinfo=UTC),
        )

        rows = mock_builder.build_inference(race_context)

        for row in rows:
            assert row.driver_career_races is not None
            assert row.driver_career_races > 0
            assert row.driver_features_available_at is not None
            assert row.driver_features_available_at.year == 2023

    def test_inference_no_future_sessions_in_weekend_features(self, mock_builder):
        """Weekend features n'incluent pas sessions futures selon session_state."""
        # Each state needs a prediction_timestamp appropriate for that session
        test_cases = [
            # (state, prediction_timestamp, expected_available, expected_unavailable)
            (
                SessionState.PRE_WEEKEND,
                datetime(2024, 3, 1, 10, 0, tzinfo=UTC),
                [],
                ["FP1", "FP2", "FP3", "QUALIFYING", "RACE"],
            ),
            (
                SessionState.FP1,
                datetime(2024, 3, 1, 14, 0, tzinfo=UTC),
                ["FP1"],
                ["FP2", "FP3", "QUALIFYING", "RACE"],
            ),
            (
                SessionState.FP2,
                datetime(2024, 3, 1, 17, 0, tzinfo=UTC),
                ["FP1", "FP2"],
                ["FP3", "QUALIFYING", "RACE"],
            ),
            (
                SessionState.FP3,
                datetime(2024, 3, 2, 10, 0, tzinfo=UTC),
                ["FP1", "FP2", "FP3"],
                ["QUALIFYING", "RACE"],
            ),
            (
                SessionState.QUALIFYING,
                datetime(2024, 3, 2, 17, 0, tzinfo=UTC),
                ["FP1", "FP2", "FP3", "QUALIFYING"],
                ["RACE"],
            ),
            (
                SessionState.PRE_RACE,
                datetime(2024, 3, 3, 10, 0, tzinfo=UTC),
                ["FP1", "FP2", "FP3", "QUALIFYING"],
                ["RACE"],
            ),
            (
                SessionState.POST_RACE,
                datetime(2024, 3, 3, 20, 0, tzinfo=UTC),
                ["FP1", "FP2", "FP3", "QUALIFYING", "RACE"],
                [],
            ),
        ]

        for state, pred_ts, expected_available, expected_unavailable in test_cases:
            race_context = make_race_context(
                2024,
                1,
                session_state=state,
                prediction_timestamp=pred_ts,
            )

            rows = mock_builder.build_inference(race_context)

            for row in rows:
                for session in expected_available:
                    avail_key = (
                        f"{session.lower()}_available"
                        if session != "QUALIFYING"
                        else "quali_available"
                    )
                    if session == "RACE":
                        continue
                    assert (
                        getattr(row, avail_key) is True
                    ), f"{avail_key} devrait être True pour {state}"

                for session in expected_unavailable:
                    if session == "RACE":
                        continue
                    avail_key = (
                        f"{session.lower()}_available"
                        if session != "QUALIFYING"
                        else "quali_available"
                    )
                    assert (
                        getattr(row, avail_key) is False
                    ), f"{avail_key} devrait être False pour {state}"
