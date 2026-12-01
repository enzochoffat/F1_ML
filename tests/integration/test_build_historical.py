from datetime import UTC, datetime
from unittest.mock import Mock, patch

import pytest

from f1_predict.data.calendar import CalendarEvent
from f1_predict.dataset.builder import DatasetBuilder
from f1_predict.domain.race import RaceContext
from f1_predict.domain.session import SessionState


class TestBuildHistorical:
    @pytest.fixture
    def mock_calendar(self):
        cal = Mock()
        cal.get_season_calendar.return_value = (
            CalendarEvent(
                season=2023,
                round=1,
                grand_prix="Bahrain Grand Prix",
                country="Bahrain",
                circuit="Bahrain International Circuit",
                start=datetime(2023, 3, 3, tzinfo=UTC),
                end=datetime(2023, 3, 5, tzinfo=UTC),
                has_sprint=False,
            ),
            CalendarEvent(
                season=2023,
                round=2,
                grand_prix="Saudi Arabian Grand Prix",
                country="Saudi Arabia",
                circuit="Jeddah Corniche Circuit",
                start=datetime(2023, 3, 17, tzinfo=UTC),
                end=datetime(2023, 3, 19, tzinfo=UTC),
                has_sprint=False,
            ),
        )
        return cal

    @pytest.fixture
    def mock_raw_store(self):
        store = Mock()

        # Create side_effect function that returns appropriate data based on race_context
        def load_side_effect(source, endpoint, params, race_context, session_name):
            race_id = race_context.race_id  # e.g., "2023-01" or "2023-02"
            is_bahrain = race_id == "2023-01"

            if endpoint == "drivers":
                return Mock(
                    payload=[
                        {
                            "driver_number": 1,
                            "broadcast_name": "Max Verstappen",
                            "abbreviation": "VER",
                            "team_name": "Red Bull Racing",
                        },
                        {
                            "driver_number": 4,
                            "broadcast_name": "Lando Norris",
                            "abbreviation": "NOR",
                            "team_name": "McLaren",
                        },
                    ]
                )

            if endpoint == "results" and params.get("session") == "Race":
                if is_bahrain:
                    return Mock(
                        payload=[
                            {
                                "Abbreviation": "VER",
                                "Position": "1",
                                "Status": "Finished",
                                "TeamName": "Red Bull Racing",
                            },
                            {
                                "Abbreviation": "NOR",
                                "Position": "2",
                                "Status": "Finished",
                                "TeamName": "McLaren",
                            },
                        ]
                    )
                else:
                    return Mock(
                        payload=[
                            {
                                "Abbreviation": "VER",
                                "Position": "1",
                                "Status": "Finished",
                                "TeamName": "Red Bull Racing",
                            },
                            {
                                "Abbreviation": "NOR",
                                "Position": "3",
                                "Status": "Finished",
                                "TeamName": "McLaren",
                            },
                        ]
                    )
            if endpoint == "session_info" and params.get("session") == "Race":
                # Legacy fallback
                if is_bahrain:
                    return Mock(
                        payload=[
                            {
                                "results_df": [
                                    {
                                        "Abbreviation": "VER",
                                        "Position": "1",
                                        "Status": "Finished",
                                        "TeamName": "Red Bull Racing",
                                    },
                                    {
                                        "Abbreviation": "NOR",
                                        "Position": "2",
                                        "Status": "Finished",
                                        "TeamName": "McLaren",
                                    },
                                ]
                            }
                        ]
                    )
                else:
                    return Mock(
                        payload=[
                            {
                                "results_df": [
                                    {
                                        "Abbreviation": "VER",
                                        "Position": "1",
                                        "Status": "Finished",
                                        "TeamName": "Red Bull Racing",
                                    },
                                    {
                                        "Abbreviation": "NOR",
                                        "Position": "3",
                                        "Status": "Finished",
                                        "TeamName": "McLaren",
                                    },
                                ]
                            }
                        ]
                    )
            if endpoint == "laps":
                return Mock(
                    payload=[
                        {
                            "results_df": [
                                {
                                    "Abbreviation": "VER",
                                    "Position": "1",
                                    "Status": "Finished",
                                    "TeamName": "Red Bull Racing",
                                },
                                {
                                    "Abbreviation": "NOR",
                                    "Position": "3",
                                    "Status": "Finished",
                                    "TeamName": "McLaren",
                                },
                            ]
                        }
                    ]
                )

            if endpoint == "laps":
                if is_bahrain:
                    return Mock(
                        payload=[
                            {"driver": "VER", "lap_time": 90.5},
                            {"driver": "NOR", "lap_time": 91.0},
                        ]
                    )
                else:
                    return Mock(
                        payload=[
                            {"driver": "VER", "lap_time": 88.5},
                            {"driver": "NOR", "lap_time": 89.0},
                        ]
                    )

            if endpoint == "session_info" and params.get("session") == "Qualifying":
                if is_bahrain:
                    return Mock(
                        payload=[
                            {
                                "results_df": [
                                    {"Abbreviation": "VER", "GridPosition": "1"},
                                    {"Abbreviation": "NOR", "GridPosition": "2"},
                                ]
                            }
                        ]
                    )
                else:
                    return Mock(
                        payload=[
                            {
                                "results_df": [
                                    {"Abbreviation": "VER", "GridPosition": "1"},
                                    {"Abbreviation": "NOR", "GridPosition": "3"},
                                ]
                            }
                        ]
                    )

            return Mock(payload=None)

        store.load.side_effect = load_side_effect
        return store

    @pytest.fixture
    def mock_fastf1(self):
        return Mock()

    @pytest.fixture
    def mock_openf1(self):
        return Mock()

    @pytest.fixture
    def mock_weather(self):
        w = Mock()
        w.get_forecast.return_value = {
            "air_temp": 25.0,
            "track_temp": 35.0,
            "humidity": 50.0,
            "rain_prob": 0.0,
            "wind_speed": 5.0,
            "available": True,
        }
        return w

    @pytest.fixture
    def mock_feature_pipeline(self):
        from datetime import UTC, datetime

        mock_ts = datetime(2023, 3, 5, 18, 0, tzinfo=UTC)
        fp = Mock()
        fp.compute_driver_features.return_value = (
            {
                "VER": {
                    "driver_career_races": 150,
                    "driver_career_wins": 50,
                    "driver_career_podiums": 90,
                    "driver_career_points": 2000.0,
                    "driver_avg_finish_last_3": 2.0,
                    "driver_avg_finish_last_5": 2.5,
                    "driver_avg_quali_last_3": 1.5,
                    "driver_avg_quali_last_5": 2.0,
                    "driver_dnf_rate_last_10": 0.1,
                    "driver_podium_rate_last_10": 0.6,
                    "driver_position_gain_last_5": 0.5,
                    "driver_recent_form_ewma": 1.8,
                    "driver_championship_position_current": 1,
                    "driver_points_current": 300.0,
                },
                "NOR": {
                    "driver_career_races": 80,
                    "driver_career_wins": 2,
                    "driver_career_podiums": 15,
                    "driver_career_points": 800.0,
                    "driver_avg_finish_last_3": 4.0,
                    "driver_avg_finish_last_5": 5.0,
                    "driver_avg_quali_last_3": 3.0,
                    "driver_avg_quali_last_5": 4.0,
                    "driver_dnf_rate_last_10": 0.0,
                    "driver_podium_rate_last_10": 0.2,
                    "driver_position_gain_last_5": 0.2,
                    "driver_recent_form_ewma": 4.2,
                    "driver_championship_position_current": 3,
                    "driver_points_current": 150.0,
                },
            },
            mock_ts,
        )
        fp.compute_constructor_features.return_value = (
            {
                "VER": {
                    "constructor_career_wins": 100,
                    "constructor_career_podiums": 180,
                    "constructor_avg_finish_last_3": 2.0,
                    "constructor_avg_finish_last_5": 2.5,
                    "constructor_avg_quali_last_5": 1.5,
                    "constructor_dnf_rate_last_10": 0.05,
                    "constructor_championship_position_current": 1,
                    "constructor_points_current": 500.0,
                },
                "NOR": {
                    "constructor_career_wins": 5,
                    "constructor_career_podiums": 30,
                    "constructor_avg_finish_last_3": 4.0,
                    "constructor_avg_finish_last_5": 5.0,
                    "constructor_avg_quali_last_5": 3.0,
                    "constructor_dnf_rate_last_10": 0.0,
                    "constructor_championship_position_current": 2,
                    "constructor_points_current": 300.0,
                },
            },
            mock_ts,
        )
        fp.compute_circuit_features.return_value = (
            {
                "VER": {
                    "driver_circuit_avg_finish": 1.5,
                    "driver_circuit_races": 3,
                    "driver_circuit_podiums": 3,
                    "constructor_circuit_avg_finish": 2.0,
                    "constructor_circuit_races": 3,
                },
                "NOR": {
                    "driver_circuit_avg_finish": 5.0,
                    "driver_circuit_races": 2,
                    "driver_circuit_podiums": 0,
                    "constructor_circuit_avg_finish": 6.0,
                    "constructor_circuit_races": 2,
                },
            },
            mock_ts,
        )
        fp.compute_weekend_features.return_value = (
            {
                "VER": {
                    "fp1_best_lap": 90.5,
                    "fp1_available": True,
                    "fp2_best_lap": 89.8,
                    "fp2_available": True,
                    "fp3_best_lap": 89.2,
                    "fp3_available": True,
                    "quali_position": 1,
                    "quali_available": True,
                    "quali_gap_to_pole": 0.0,
                    "sprint_position": None,
                    "sprint_available": False,
                    "sprint_grid_position": None,
                    "sprint_points": None,
                    "sprint_fastest_lap": None,
                    "grid_position": 1,
                    "grid_available": True,
                },
                "NOR": {
                    "fp1_best_lap": 91.0,
                    "fp1_available": True,
                    "fp2_best_lap": 90.5,
                    "fp2_available": True,
                    "fp3_best_lap": 90.0,
                    "fp3_available": True,
                    "quali_position": 2,
                    "quali_available": True,
                    "quali_gap_to_pole": 0.2,
                    "sprint_position": None,
                    "sprint_available": False,
                    "sprint_grid_position": None,
                    "sprint_points": None,
                    "sprint_fastest_lap": None,
                    "grid_position": 2,
                    "grid_available": True,
                },
            },
            {"FP1": mock_ts, "FP2": mock_ts, "FP3": mock_ts, "Qualifying": mock_ts},
        )
        fp.compute_weather_features.return_value = (
            {
                "forecast_air_temp": 25.0,
                "forecast_track_temp": 35.0,
                "forecast_humidity": 50.0,
                "forecast_rain_prob": 0.0,
                "forecast_wind_speed": 5.0,
                "weather_available": True,
            },
            mock_ts,
        )
        fp.compute_recent_form.return_value = (
            {
                "VER": {"driver_recent_form_ewma": 1.8},
                "NOR": {"driver_recent_form_ewma": 4.2},
            },
            mock_ts,
        )
        return fp

    def test_build_historical_creates_partitions(
        self,
        tmp_path,
        mock_calendar,
        mock_fastf1,
        mock_openf1,
        mock_raw_store,
        mock_weather,
        mock_feature_pipeline,
    ):
        builder = DatasetBuilder(
            calendar=mock_calendar,
            fastf1_client=mock_fastf1,
            openf1_client=mock_openf1,
            weather_client=mock_weather,
            feature_pipeline=mock_feature_pipeline,
            raw_store=mock_raw_store,
        )

        output_dir = tmp_path / "dataset_v1"
        df = builder.build_historical(
            seasons=[2023],
            dataset_version="dataset_v1",
            feature_version="feature_v1",
            output_dir=output_dir,
        )

        # Vérifications
        assert len(df) == 4  # 2 GP × 2 drivers
        assert (output_dir / "season=2023" / "round=01" / "main.parquet").exists()
        assert (output_dir / "season=2023" / "round=02" / "main.parquet").exists()

        # PK unique
        dup = df.duplicated(subset=["season", "round", "driver_code"]).sum()
        assert dup == 0

        # Target renseigné (POST_RACE)
        for _, row in df.iterrows():
            assert row["finishing_position"] is not None
            assert row["dnf"] is not None
            assert row["podium"] is not None

        # Features weekend présentes
        assert "fp1_best_lap" in df.columns
        assert "fp1_available" in df.columns
        assert df["fp1_available"].all()

        # Metadata checksum
        for season_dir in output_dir.glob("season=*"):
            for round_dir in season_dir.glob("round=*"):
                meta_path = list(round_dir.glob("*.meta.json"))[0]
                import json

                meta = json.loads(meta_path.read_text())
                assert meta["dataset_version"] == "dataset_v1"
                assert meta["feature_version"] == "feature_v1"
                assert "checksum_sha256" in meta
                assert meta["n_rows"] == 2
                assert "schema_version" in meta

    def test_build_historical_incremental_skips_existing(
        self,
        tmp_path,
        mock_calendar,
        mock_fastf1,
        mock_openf1,
        mock_raw_store,
        mock_weather,
        mock_feature_pipeline,
    ):
        builder = DatasetBuilder(
            calendar=mock_calendar,
            fastf1_client=mock_fastf1,
            openf1_client=mock_openf1,
            weather_client=mock_weather,
            feature_pipeline=mock_feature_pipeline,
            raw_store=mock_raw_store,
        )

        output_dir = tmp_path / "dataset_v1"
        output_dir.mkdir(parents=True)

        # Créer une partition existante pour round=01
        existing_dir = output_dir / "season=2023" / "round=01"
        existing_dir.mkdir(parents=True)
        (existing_dir / "main.parquet").write_text("dummy")
        (existing_dir / "main.parquet.meta.json").write_text('{"n_rows": 2}')

        df = builder.build_historical_incremental(
            seasons=[2023],
            dataset_version="dataset_v1",
            feature_version="feature_v1",
            output_dir=output_dir,
        )

        # Seulement round=02 devrait être traité
        assert len(df) == 2  # 1 GP × 2 drivers
        assert (output_dir / "season=2023" / "round=02" / "main.parquet").exists()

    def test_build_inference_next_race(
        self,
        mock_calendar,
        mock_fastf1,
        mock_openf1,
        mock_raw_store,
        mock_weather,
        mock_feature_pipeline,
    ):
        builder = DatasetBuilder(
            calendar=mock_calendar,
            fastf1_client=mock_fastf1,
            openf1_client=mock_openf1,
            weather_client=mock_weather,
            feature_pipeline=mock_feature_pipeline,
            raw_store=mock_raw_store,
        )

        # Mock resolve_next_race
        with patch("f1_predict.dataset.builder.resolve_next_race") as mock_resolve:
            race_ctx = RaceContext(
                season=2023,
                round=1,
                grand_prix="Bahrain Grand Prix",
                country="Bahrain",
                circuit="Bahrain International Circuit",
                start=datetime(2023, 3, 3, tzinfo=UTC),
                end=datetime(2023, 3, 5, tzinfo=UTC),
                has_sprint=False,
                current_state=SessionState.PRE_RACE,
                completed_sessions=(),
                available_sessions=("FP1", "FP2", "FP3", "QUALIFYING", "RACE"),
                prediction_timestamp=datetime.now(UTC),
            )
            mock_resolve.return_value = race_ctx

            rows = builder.build_inference_next_race(
                dataset_version="dataset_v1",
                feature_version="feature_v1",
            )

            assert rows is not None
            assert len(rows) == 2
            assert all(r.session_state == "PRE_RACE" for r in rows)
            assert all(r.finishing_position is None for r in rows)
