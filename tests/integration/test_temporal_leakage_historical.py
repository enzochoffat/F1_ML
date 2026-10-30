from datetime import UTC, datetime

import pandas as pd
import pytest

from f1_predict.dataset.temporal import filter_historical_data
from f1_predict.domain.race import RaceContext
from f1_predict.domain.session import SessionState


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
            end=datetime(2023, 3, 5, tzinfo=UTC),
            has_sprint=False,
            current_state=SessionState.POST_RACE,
            completed_sessions=("FP1", "FP2", "FP3", "QUALIFYING", "RACE"),
            available_sessions=("FP1", "FP2", "FP3", "QUALIFYING", "RACE"),
            prediction_timestamp=datetime(2023, 3, 5, 18, 0, tzinfo=UTC),  # fin course
        )

    def test_filter_historical_data_drops_future_laps(self, race_context_post_race):
        """Le filtre temporel doit supprimer les tours après prediction_timestamp."""
        pred_ts = datetime(2023, 3, 5, 18, 0, tzinfo=UTC)
        df = pd.DataFrame(
            {
                "lap_start_time": [
                    datetime(2023, 3, 5, 17, 0, tzinfo=UTC),  # avant -> keep
                    datetime(2023, 3, 5, 18, 30, tzinfo=UTC),  # après -> drop
                    datetime(2023, 3, 5, 18, 5, tzinfo=UTC),  # dans buffer 5min -> drop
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
                prediction_timestamp=datetime(2023, 3, 5, 18, 0),  # naïve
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
                    datetime(2023, 3, 5, 17, 56, tzinfo=UTC),  # 4 min avant -> drop (buffer 5 min)
                    datetime(2023, 3, 5, 17, 54, tzinfo=UTC),  # 6 min avant -> keep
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

    def test_get_available_sessions_for_state_pre_weekend(self):
        all_sessions = ["FP1", "FP2", "QUALIFYING", "RACE"]
        from f1_predict.dataset.temporal import get_available_sessions_for_state

        assert get_available_sessions_for_state(all_sessions, SessionState.PRE_WEEKEND, False) == []

    def test_get_available_sessions_for_state_fp1_only(self):
        all_sessions = ["FP1", "FP2", "QUALIFYING", "RACE"]
        from f1_predict.dataset.temporal import get_available_sessions_for_state

        assert get_available_sessions_for_state(all_sessions, SessionState.FP1, False) == ["FP1"]

    def test_get_available_sessions_for_state_fp2_includes_fp1(self):
        all_sessions = ["FP1", "FP2", "QUALIFYING", "RACE"]
        from f1_predict.dataset.temporal import get_available_sessions_for_state

        assert get_available_sessions_for_state(all_sessions, SessionState.FP2, False) == [
            "FP1",
            "FP2",
        ]

    def test_get_available_sessions_for_state_fp3_includes_all_practice(self):
        all_sessions = ["FP1", "FP2", "FP3", "QUALIFYING", "RACE"]
        from f1_predict.dataset.temporal import get_available_sessions_for_state

        assert get_available_sessions_for_state(all_sessions, SessionState.FP3, False) == [
            "FP1",
            "FP2",
            "FP3",
        ]

    def test_get_available_sessions_for_state_qualifying_includes_practice(self):
        all_sessions = ["FP1", "FP2", "FP3", "Qualifying", "RACE"]
        from f1_predict.dataset.temporal import get_available_sessions_for_state

        assert get_available_sessions_for_state(all_sessions, SessionState.QUALIFYING, False) == [
            "FP1",
            "FP2",
            "FP3",
            "Qualifying",
        ]

    def test_get_available_sessions_for_state_pre_race_includes_practice_quali(self):
        all_sessions = ["FP1", "FP2", "FP3", "Qualifying", "RACE"]
        from f1_predict.dataset.temporal import get_available_sessions_for_state

        assert get_available_sessions_for_state(all_sessions, SessionState.PRE_RACE, False) == [
            "FP1",
            "FP2",
            "FP3",
            "Qualifying",
        ]

    def test_get_available_sessions_for_state_post_race_all_sessions(self):
        all_sessions = ["FP1", "FP2", "FP3", "QUALIFYING", "RACE"]
        from f1_predict.dataset.temporal import get_available_sessions_for_state

        assert (
            get_available_sessions_for_state(all_sessions, SessionState.POST_RACE, False)
            == all_sessions
        )

    def test_get_available_sessions_for_state_sprint_weekend_includes_sprint(self):
        sessions = ["FP1", "Sprint Qualifying", "Sprint", "Qualifying", "RACE"]
        from f1_predict.dataset.temporal import get_available_sessions_for_state

        avail = get_available_sessions_for_state(sessions, SessionState.QUALIFYING, True)
        assert "Sprint Qualifying" in avail
        assert "Sprint" in avail
        assert "Qualifying" in avail

    def test_get_available_sessions_for_state_sprint_qualifying_state(self):
        sessions = ["FP1", "FP2", "FP3", "Sprint Qualifying", "Sprint", "QUALIFYING", "RACE"]
        from f1_predict.dataset.temporal import get_available_sessions_for_state

        avail = get_available_sessions_for_state(sessions, SessionState.SPRINT_QUALIFYING, True)
        assert "FP1" in avail
        assert "FP2" in avail
        assert "FP3" in avail
        assert "Sprint Qualifying" in avail
        # Current impl groups sprint sessions together
        assert "Sprint" in avail
        assert "QUALIFYING" not in avail

    def test_driver_features_use_only_past_races(self):
        """
        Les features driver (career, last N) ne doivent utiliser que courses
        terminées AVANT la course cible.
        """
        # Ce test nécessite un builder réel avec raw_store mocké
        # Vérifier que _get_completed_races_before filtre correctement
        pass  # TODO: implémenter avec mock calendar

    def test_championship_position_is_pre_race(self):
        """
        driver_championship_position_current doit refléter le championnat
        AVANT la course (pas après).
        """
        # TODO: vérifier que le calcul utilise standings de la course précédente
        pass

    def test_weekend_features_only_available_sessions(self, race_context_post_race):
        """
        Pour un GP historique (POST_RACE), toutes les sessions sont disponibles.
        Pour inférence PRE_RACE, seulement FP1/FP2/FP3/Quali.
        """
        from f1_predict.dataset.temporal import get_available_sessions_for_state

        all_sessions = ["FP1", "FP2", "FP3", "Qualifying", "RACE"]

        # PRE_RACE -> pas de Race
        avail = get_available_sessions_for_state(all_sessions, SessionState.PRE_RACE, False)
        assert "RACE" not in avail
        assert "Qualifying" in avail

        # POST_RACE -> tout
        avail = get_available_sessions_for_state(all_sessions, SessionState.POST_RACE, False)
        assert "RACE" in avail
