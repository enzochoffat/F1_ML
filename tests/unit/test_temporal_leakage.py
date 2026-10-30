from datetime import UTC, datetime

import pandas as pd
import pytest

from f1_predict.dataset.temporal import filter_historical_data, get_available_sessions_for_state
from f1_predict.domain.race import RaceContext
from f1_predict.domain.session import SessionState


def _race_context():
    return RaceContext(
        season=2024,
        round=18,
        grand_prix="Test",
        country="Test",
        circuit="Test",
        start=datetime(2024, 9, 20, tzinfo=UTC),
        end=datetime(2024, 9, 22, tzinfo=UTC),
        prediction_timestamp=datetime(2024, 9, 21, 12, 0, tzinfo=UTC),
    )


def test_filter_removes_future_laps():
    pred_ts = datetime(2024, 9, 21, 12, 0, tzinfo=UTC)
    df = pd.DataFrame(
        {
            "lap_start_time": [
                datetime(2024, 9, 21, 11, 0, tzinfo=UTC),  # avant -> keep
                datetime(2024, 9, 21, 13, 0, tzinfo=UTC),  # après -> drop
            ]
        }
    )
    race_ctx = _race_context()
    filtered = filter_historical_data(
        df,
        prediction_timestamp=pred_ts,
        race_context=race_ctx,
        session_state=SessionState.PRE_RACE,
    )
    assert len(filtered) == 1
    assert filtered.iloc[0]["lap_start_time"] == datetime(2024, 9, 21, 11, 0, tzinfo=UTC)


def test_filter_rejects_naive_timestamp():
    df = pd.DataFrame({"lap_start_time": [datetime(2024, 9, 21, 11, 0, tzinfo=UTC)]})
    race_ctx = _race_context()
    with pytest.raises(ValueError, match="timezone-aware"):
        filter_historical_data(
            df,
            prediction_timestamp=datetime(2024, 9, 21, 12, 0),  # naïve
            race_context=race_ctx,
            session_state=SessionState.PRE_RACE,
        )


def test_filter_keeps_all_when_no_timestamp_column():
    df = pd.DataFrame({"value": [1, 2, 3]})
    race_ctx = _race_context()
    pred_ts = datetime(2024, 9, 21, 12, 0, tzinfo=UTC)
    filtered = filter_historical_data(
        df,
        prediction_timestamp=pred_ts,
        race_context=race_ctx,
        session_state=SessionState.PRE_RACE,
    )
    assert len(filtered) == 3


def test_filter_buffer_5_minutes():
    pred_ts = datetime(2024, 9, 21, 12, 0, tzinfo=UTC)
    df = pd.DataFrame(
        {
            "lap_start_time": [
                datetime(2024, 9, 21, 11, 56, tzinfo=UTC),  # 4 min avant -> drop (buffer 5 min)
                datetime(2024, 9, 21, 11, 54, tzinfo=UTC),  # 6 min avant -> keep
            ]
        }
    )
    race_ctx = _race_context()
    filtered = filter_historical_data(
        df,
        prediction_timestamp=pred_ts,
        race_context=race_ctx,
        session_state=SessionState.PRE_RACE,
    )
    assert len(filtered) == 1
    assert filtered.iloc[0]["lap_start_time"] == datetime(2024, 9, 21, 11, 54, tzinfo=UTC)


class TestGetAvailableSessionsForState:
    def test_pre_weekend_no_sessions(self):
        all_sessions = ["FP1", "FP2", "Qualifying", "Race"]
        assert get_available_sessions_for_state(all_sessions, SessionState.PRE_WEEKEND, False) == []

    def test_fp1_only(self):
        all_sessions = ["FP1", "FP2", "Qualifying", "Race"]
        assert get_available_sessions_for_state(all_sessions, SessionState.FP1, False) == ["FP1"]

    def test_fp2_includes_fp1(self):
        all_sessions = ["FP1", "FP2", "Qualifying", "Race"]
        assert get_available_sessions_for_state(all_sessions, SessionState.FP2, False) == [
            "FP1",
            "FP2",
        ]

    def test_fp3_includes_all_practice(self):
        all_sessions = ["FP1", "FP2", "FP3", "Qualifying", "Race"]
        assert get_available_sessions_for_state(all_sessions, SessionState.FP3, False) == [
            "FP1",
            "FP2",
            "FP3",
        ]

    def test_qualifying_includes_practice(self):
        all_sessions = ["FP1", "FP2", "FP3", "Qualifying", "Race"]
        assert get_available_sessions_for_state(all_sessions, SessionState.QUALIFYING, False) == [
            "FP1",
            "FP2",
            "FP3",
            "Qualifying",
        ]

    def test_pre_race_includes_practice_quali(self):
        all_sessions = ["FP1", "FP2", "FP3", "Qualifying", "Race"]
        assert get_available_sessions_for_state(all_sessions, SessionState.PRE_RACE, False) == [
            "FP1",
            "FP2",
            "FP3",
            "Qualifying",
        ]

    def test_post_race_all_sessions(self):
        all_sessions = ["FP1", "FP2", "FP3", "Qualifying", "Race"]
        assert (
            get_available_sessions_for_state(all_sessions, SessionState.POST_RACE, False)
            == all_sessions
        )

    def test_sprint_weekend_includes_sprint(self):
        sessions = ["FP1", "Sprint Qualifying", "Sprint", "Qualifying", "Race"]
        avail = get_available_sessions_for_state(sessions, SessionState.QUALIFYING, True)
        assert "Sprint Qualifying" in avail
        assert "Sprint" in avail
        assert "Qualifying" in avail

    def test_sprint_qualifying_state(self):
        sessions = ["FP1", "FP2", "FP3", "Sprint Qualifying", "Sprint", "Qualifying", "Race"]
        avail = get_available_sessions_for_state(sessions, SessionState.SPRINT_QUALIFYING, True)
        assert "FP1" in avail
        assert "FP2" in avail
        assert "FP3" in avail
        assert "Sprint Qualifying" in avail
        # Current impl groups sprint sessions together
        assert "Sprint" in avail
        assert "Qualifying" not in avail
