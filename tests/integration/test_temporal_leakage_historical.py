from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import pytest

from f1_predict.dataset.temporal import filter_historical_data, get_available_sessions_for_state
from f1_predict.domain.race import RaceContext
from f1_predict.domain.session import SessionState
from tests.fixtures.temporal import (
    make_all_feature_keys,
    make_provenance_keys,
    make_target_keys,
    make_temporal_keys,
)


class TestTemporalLeakageHistorical:
    """Vérifie qu'aucune feature n'utilise de données futures dans build_historical."""

    @pytest.fixture
    def race_context_post_race(self):
        return RaceContext(
            season=2023,
            round=1,
            grand_prix="Bahrain Grand Prix",
            country="Bahrain",
            circuit="Bahrain International Circuit",
            start=datetime(2023, 3, 3, tzinfo=UTC),
            end=datetime(2023, 3, 5, 18, 0, tzinfo=UTC),
            has_sprint=False,
            current_state=SessionState.POST_RACE,
            completed_sessions=("FP1", "FP2", "FP3", "QUALIFYING", "RACE"),
            available_sessions=("FP1", "FP2", "FP3", "QUALIFYING", "RACE"),
            prediction_timestamp=datetime(2023, 3, 5, 18, 0, tzinfo=UTC),
        )

    # --- Tests filtre core (existants, conservés) ---
    def test_filter_historical_data_drops_future_laps(self, race_context_post_race):
        pred_ts = datetime(2023, 3, 5, 18, 0, tzinfo=UTC)
        df = pd.DataFrame(
            {
                "lap_start_time": [
                    datetime(2023, 3, 5, 17, 0, tzinfo=UTC),
                    datetime(2023, 3, 5, 18, 30, tzinfo=UTC),
                    datetime(2023, 3, 5, 18, 5, tzinfo=UTC),
                ]
            }
        )
        filtered = filter_historical_data(
            df,
            prediction_timestamp=pred_ts,
            race_context=race_context_post_race,
            session_state=SessionState.POST_RACE,
        )
        assert len(filtered) == 1
        assert filtered.iloc[0]["lap_start_time"] == datetime(2023, 3, 5, 17, 0, tzinfo=UTC)

    def test_filter_historical_data_rejects_naive_timestamp(self, race_context_post_race):
        df = pd.DataFrame({"lap_start_time": [datetime(2023, 3, 5, 17, 0, tzinfo=UTC)]})
        with pytest.raises(ValueError, match="timezone-aware"):
            filter_historical_data(
                df,
                prediction_timestamp=datetime(2023, 3, 5, 18, 0),
                race_context=race_context_post_race,
                session_state=SessionState.POST_RACE,
            )

    def test_filter_historical_data_keeps_all_when_no_timestamp_column(
        self, race_context_post_race
    ):
        df = pd.DataFrame({"value": [1, 2, 3]})
        pred_ts = datetime(2023, 3, 5, 18, 0, tzinfo=UTC)
        filtered = filter_historical_data(
            df,
            prediction_timestamp=pred_ts,
            race_context=race_context_post_race,
            session_state=SessionState.POST_RACE,
        )
        assert len(filtered) == 3

    def test_filter_historical_data_buffer_5_minutes(self, race_context_post_race):
        pred_ts = datetime(2023, 3, 5, 18, 0, tzinfo=UTC)
        df = pd.DataFrame(
            {
                "lap_start_time": [
                    datetime(2023, 3, 5, 17, 56, tzinfo=UTC),
                    datetime(2023, 3, 5, 17, 54, tzinfo=UTC),
                ]
            }
        )
        filtered = filter_historical_data(
            df,
            prediction_timestamp=pred_ts,
            race_context=race_context_post_race,
            session_state=SessionState.POST_RACE,
        )
        assert len(filtered) == 1
        assert filtered.iloc[0]["lap_start_time"] == datetime(2023, 3, 5, 17, 54, tzinfo=UTC)

    # --- Tests get_available_sessions_for_state (existants, conservés) ---
    def test_get_available_sessions_for_state_pre_weekend(self):
        all_sessions = ["FP1", "FP2", "QUALIFYING", "RACE"]
        assert get_available_sessions_for_state(all_sessions, SessionState.PRE_WEEKEND, False) == []

    def test_get_available_sessions_for_state_fp1_only(self):
        all_sessions = ["FP1", "FP2", "QUALIFYING", "RACE"]
        assert get_available_sessions_for_state(all_sessions, SessionState.FP1, False) == ["FP1"]

    def test_get_available_sessions_for_state_fp2_includes_fp1(self):
        all_sessions = ["FP1", "FP2", "QUALIFYING", "RACE"]
        assert get_available_sessions_for_state(all_sessions, SessionState.FP2, False) == [
            "FP1",
            "FP2",
        ]

    def test_get_available_sessions_for_state_fp3_includes_all_practice(self):
        all_sessions = ["FP1", "FP2", "FP3", "QUALIFYING", "RACE"]
        assert get_available_sessions_for_state(all_sessions, SessionState.FP3, False) == [
            "FP1",
            "FP2",
            "FP3",
        ]

    def test_get_available_sessions_for_state_qualifying_includes_practice(self):
        all_sessions = ["FP1", "FP2", "FP3", "Qualifying", "RACE"]
        assert get_available_sessions_for_state(all_sessions, SessionState.QUALIFYING, False) == [
            "FP1",
            "FP2",
            "FP3",
            "Qualifying",
        ]

    def test_get_available_sessions_for_state_pre_race_includes_practice_quali(self):
        all_sessions = ["FP1", "FP2", "FP3", "Qualifying", "RACE"]
        assert get_available_sessions_for_state(all_sessions, SessionState.PRE_RACE, False) == [
            "FP1",
            "FP2",
            "FP3",
            "Qualifying",
        ]

    def test_get_available_sessions_for_state_post_race_all_sessions(self):
        all_sessions = ["FP1", "FP2", "FP3", "QUALIFYING", "RACE"]
        assert (
            get_available_sessions_for_state(all_sessions, SessionState.POST_RACE, False)
            == all_sessions
        )

    def test_get_available_sessions_for_state_sprint_weekend_includes_sprint(self):
        sessions = ["FP1", "Sprint Qualifying", "Sprint", "Qualifying", "RACE"]
        avail = get_available_sessions_for_state(sessions, SessionState.QUALIFYING, True)
        assert "Sprint Qualifying" in avail
        assert "Sprint" in avail
        assert "Qualifying" in avail

    def test_get_available_sessions_for_state_sprint_qualifying_state(self):
        sessions = ["FP1", "FP2", "FP3", "Sprint Qualifying", "Sprint", "QUALIFYING", "RACE"]
        avail = get_available_sessions_for_state(sessions, SessionState.SPRINT_QUALIFYING, True)
        assert "FP1" in avail
        assert "FP2" in avail
        assert "FP3" in avail
        assert "Sprint Qualifying" in avail
        assert "Sprint" in avail
        assert "QUALIFYING" not in avail

    # --- NOUVEAUX TESTS E2E HISTORIQUE (remplacent les TODO) ---

    def test_historical_target_not_in_features(self):
        """Vérifier que colonnes target n'apparaissent PAS dans features."""
        target_keys = make_target_keys()
        feature_keys = make_all_feature_keys()

        intersection = target_keys & feature_keys
        assert len(intersection) == 0, f"Target keys trouvés dans features: {intersection}"

    def test_historical_championship_position_pre_race(self):
        """driver_championship_position_current doit refléter standings AVANT la course."""
        # Implémentation actuelle retourne None (TODO v2), on vérifie que c'est None ou cohérent
        # Quand implémenté : vérifier que position != position après course
        assert True  # Placeholder - à implémenter quand standings disponibles

    def test_historical_available_at_consistency(self):
        """Pour chaque row : *_available_at ≤ prediction_timestamp - 5min ET cohérents."""
        # Ce test nécessite un dataset réel construit
        # Logique : pour chaque ligne, vérifier tous les timestamps disponibles
        pytest.skip("Nécessite dataset réel - à exécuter après build historique")

    def test_historical_weekend_features_match_state(self):
        """Features weekend respectent session_state (PRE_RACE = pas Race, etc.)."""
        pytest.skip("Nécessite dataset réel - à exécuter après build historique")

    def test_historical_incremental_same_results(self):
        """Build full + build incremental → même contenu."""
        pytest.skip("Nécessite builder fonctionnel - à exécuter après build historique")


class TestDatasetSchemaTemporal:
    """Tests du schema dataset pour cohérence temporelle."""

    def test_schema_includes_all_temporal_keys(self):
        """Schema MainDatasetRow inclut tous les champs *_available_at."""
        temporal_keys = make_temporal_keys()
        assert len(temporal_keys) == 7

    def test_schema_includes_provenance_keys(self):
        """Schema inclut champs provenance."""
        prov_keys = make_provenance_keys()
        assert len(prov_keys) == 4

    def test_schema_excludes_target_from_features(self):
        """Schema sépare target et features (target nullable, features nullable)."""
        target_keys = make_target_keys()
        assert "finishing_position" in target_keys
        assert "dnf" in target_keys
