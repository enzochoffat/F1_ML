from __future__ import annotations

from datetime import UTC, datetime

from structlog.stdlib import BoundLogger

from f1_predict.config.logging import get_logger
from f1_predict.config.settings import get_settings
from f1_predict.data.calendar import CalendarEvent, SeasonNotFoundError
from f1_predict.domain.race import RaceContext
from f1_predict.domain.session import SessionState

__all__ = [
    "available_sessions_for",
    "derive_state",
    "event_to_context",
    "resolve_next_race",
    "CONVENTIONAL_SESSIONS",
    "SPRINT_SESSIONS",
]

CONVENTIONAL_SESSIONS: tuple[str, ...] = ("FP1", "FP2", "FP3", "QUALIFYING", "RACE")
SPRINT_SESSIONS: tuple[str, ...] = ("FP1", "SPRINT_QUALIFYING", "SPRINT", "QUALIFYING", "RACE")


def available_sessions_for(event: CalendarEvent) -> tuple[str, ...]:
    return SPRINT_SESSIONS if event.has_sprint else CONVENTIONAL_SESSIONS


def derive_state(event: CalendarEvent, *, now: datetime) -> SessionState:
    if now.tzinfo is None:
        raise ValueError("must be timezone-aware")
    if now < event.start:
        return SessionState.PRE_WEEKEND
    if now > event.end:
        return SessionState.POST_RACE
    return SessionState.PRACTICE


def event_to_context(
    event: CalendarEvent,
    *,
    now: datetime,
    current_state: SessionState | str | None = None,
    completed_sessions: tuple[str, ...] | list[str] = (),
    prediction_timestamp: datetime | None = None,
) -> RaceContext:
    if now.tzinfo is None:
        raise ValueError("must be timezone-aware")
    if isinstance(current_state, str):
        eff_state = SessionState.from_str(current_state)
    elif current_state is None:
        eff_state = derive_state(event, now=now)
    else:  # current_state is SessionState
        eff_state = current_state  # type: ignore[unreachable]
    eff_ts = now if prediction_timestamp is None else prediction_timestamp
    if eff_ts.tzinfo is None:
        raise ValueError("must be timezone-aware")
    available = available_sessions_for(event)
    completed = tuple(completed_sessions)

    return RaceContext(
        season=event.season,
        round=event.round,
        grand_prix=event.grand_prix,
        country=event.country,
        circuit=event.circuit,
        start=event.start,
        end=event.end,
        has_sprint=event.has_sprint,
        current_state=eff_state,
        completed_sessions=completed,
        available_sessions=available,
        prediction_timestamp=eff_ts,
    )


def resolve_next_race(
    calendar,
    *,
    now: datetime | None = None,
    season: int | None = None,
    max_season_ahead: int = 1,
    logger: BoundLogger | None = None,
) -> RaceContext | None:
    eff_now = now if now is not None else datetime.now(UTC)
    if eff_now.tzinfo is None:
        raise ValueError("must be timezone-aware")
    if max_season_ahead < 0:
        raise ValueError("max_season_ahead must be >= 0")
    log = logger or get_logger(__name__)
    log.info(
        "next_race.resolve.start",
        now=eff_now.isoformat(),
        season=season,
        max_season_ahead=max_season_ahead,
    )
    base = season if season is not None else get_settings().data.season
    for s in range(base, base + max_season_ahead + 1):
        try:
            event = calendar.get_next_race(s, now=eff_now)
        except SeasonNotFoundError:
            continue
        if event is None:
            continue
        ctx = event_to_context(event, now=eff_now)
        log.info("next_race.resolve.done", **ctx.to_log_dict())
        return ctx
    log.info(
        "next_race.resolve.empty",
        season=base,
        max_season_ahead=max_season_ahead,
        now=eff_now.isoformat(),
    )
    return None
