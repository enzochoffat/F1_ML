from __future__ import annotations

from datetime import datetime

import pandas as pd

from f1_predict.config.logging import get_logger
from f1_predict.domain.race import RaceContext
from f1_predict.domain.session import SessionState

LOGGER = get_logger(__name__)


def filter_historical_data(
    df: pd.DataFrame,
    *,
    prediction_timestamp: datetime,
    race_context: RaceContext,
    session_state: SessionState,
    timestamp_columns: dict[str, str] | None = None,
) -> pd.DataFrame:
    """
    Filtre un DataFrame pour ne garder que les lignes dont le timestamp
    de disponibilité est <= prediction_timestamp (anti-leakage).
    """
    if prediction_timestamp.tzinfo is None:
        raise ValueError("prediction_timestamp must be timezone-aware")

    if timestamp_columns is None:
        timestamp_columns = {
            "session_result": "session_date_end",
            "laps": "lap_start_time",
            "position": "date",
            "intervals": "date",
            "stints": "lap_start",
            "pit": "date",
            "weather": "date",
            "race_control": "date",
        }

    initial_len = len(df)
    filtered = df.copy()

    for source_col, ts_col in timestamp_columns.items():
        if ts_col not in filtered.columns:
            continue

        ts_series = pd.to_datetime(filtered[ts_col], utc=True)

        buffer = pd.Timedelta(minutes=5)
        # Garde seulement les données <= prediction_timestamp (passé)
        mask = ts_series <= (prediction_timestamp - buffer)

        dropped = (~mask).sum()
        if dropped > 0:
            LOGGER.warning(
                "temporal.filter.dropped_future_rows",
                source=source_col,
                dropped=int(dropped),
                kept=int(mask.sum()),
                prediction_timestamp=prediction_timestamp.isoformat(),
            )
        filtered = filtered[mask]

    final_len = len(filtered)
    if final_len != initial_len:
        LOGGER.info(
            "temporal.filter.done",
            initial=initial_len,
            final=final_len,
            dropped=initial_len - final_len,
        )

    return filtered.reset_index(drop=True)


def get_available_sessions_for_state(
    all_sessions: list[str],
    session_state: SessionState,
    has_sprint: bool,
) -> list[str]:
    """
    Retourne les sessions disponibles selon l'état du week-end.
    Utilisé pour déterminer quelles features week-end peuvent être calculées.
    """
    sprint_sessions = {"Sprint Qualifying", "Sprint"}

    if session_state == SessionState.PRE_WEEKEND:
        return []

    if session_state in (SessionState.PRACTICE, SessionState.FP1):
        return [s for s in all_sessions if s == "FP1"]

    if session_state == SessionState.FP2:
        return [s for s in all_sessions if s in ["FP1", "FP2"]]

    if session_state == SessionState.FP3:
        return [s for s in all_sessions if s in ["FP1", "FP2", "FP3"]]

    if session_state in (SessionState.SPRINT_QUALIFYING, SessionState.SPRINT):
        base = [s for s in all_sessions if s in ["FP1", "FP2", "FP3"]]
        if has_sprint:
            base += [s for s in all_sessions if s in sprint_sessions]
        return base

    if session_state == SessionState.QUALIFYING:
        base = [s for s in all_sessions if s in ["FP1", "FP2", "FP3", "Qualifying"]]
        if has_sprint:
            base += [s for s in all_sessions if s in sprint_sessions]
        return base

    if session_state == SessionState.PRE_RACE:
        base = [s for s in all_sessions if s in ["FP1", "FP2", "FP3", "Qualifying"]]
        if has_sprint:
            base += [s for s in all_sessions if s in sprint_sessions]
        return base

    # POST_RACE : toutes
    return all_sessions
