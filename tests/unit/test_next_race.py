"""DATA-002 — Tests du resolver prochain GP (next_race)."""

from __future__ import annotations

import os
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from f1_predict.config import get_settings, reset_logging
from f1_predict.config.settings import DataSettings
from f1_predict.data import (
    CalendarEvent,
    InMemoryCalendarProvider,
    RaceCalendar,
    SeasonNotFoundError,
    available_sessions_for,
    derive_state,
    event_to_context,
    resolve_next_race,
)
from f1_predict.domain.race import RaceContext


@pytest.fixture(autouse=True)
def _clean_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """Isole chaque test : pas de F1_* résiduel, CWD vide, cache et logging vidés."""
    for var in [v for v in os.environ if v.startswith("F1_")]:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    reset_logging()
    yield
    reset_logging()
    get_settings.cache_clear()


def _make_event(**overrides: Any) -> CalendarEvent:
    base: dict[str, Any] = {
        "season": 2026,
        "round": 18,
        "grand_prix": "Singapore Grand Prix",
        "country": "Singapore",
        "circuit": "Marina Bay Street Circuit",
        "start": datetime(2026, 10, 2, 12, 0, tzinfo=UTC),
        "end": datetime(2026, 10, 4, 14, 0, tzinfo=UTC),
        "has_sprint": False,
        "event_format": "conventional",
    }
    base.update(overrides)
    return CalendarEvent(**base)


def _make_two_events() -> tuple[CalendarEvent, CalendarEvent]:
    singapore = _make_event()
    austin = _make_event(
        round=19,
        grand_prix="United States Grand Prix",
        country="United States",
        circuit="Circuit of the Americas",
        start=datetime(2026, 10, 16, 12, 0, tzinfo=UTC),
        end=datetime(2026, 10, 18, 19, 0, tzinfo=UTC),
        has_sprint=True,
        event_format="sprint",
    )
    return singapore, austin


def _make_cal(
    events: tuple[CalendarEvent, ...] | list[CalendarEvent],
    season: int = 2026,
) -> RaceCalendar:
    return RaceCalendar(
        InMemoryCalendarProvider(events),
        data_settings=DataSettings(season=season),
    )


# ---------------------------------------------------------------------------
# 1. available_sessions_for
# ---------------------------------------------------------------------------
def test_available_sessions_for_conventional() -> None:
    event = _make_event(has_sprint=False)
    assert available_sessions_for(event) == ("FP1", "FP2", "FP3", "QUALIFYING", "RACE")


def test_available_sessions_for_sprint() -> None:
    event = _make_event(has_sprint=True)
    expected = ("FP1", "SPRINT_QUALIFYING", "SPRINT", "QUALIFYING", "RACE")
    assert available_sessions_for(event) == expected


# ---------------------------------------------------------------------------
# 2. derive_state — V1 purement temporelle (PRACTICE seul pendant week-end)
# ---------------------------------------------------------------------------
def test_derive_state_pre_weekend() -> None:
    event = _make_event()
    now = datetime(2026, 9, 1, 12, 0, tzinfo=UTC)
    assert derive_state(event, now=now) == "PRE_WEEKEND"


def test_derive_state_during_weekend() -> None:
    event = _make_event()
    now = datetime(2026, 10, 3, 12, 0, tzinfo=UTC)  # pendant Singapour
    assert derive_state(event, now=now) == "PRACTICE"


def test_derive_state_post_race() -> None:
    event = _make_event()
    now = datetime(2026, 10, 5, 12, 0, tzinfo=UTC)  # après end
    assert derive_state(event, now=now) == "POST_RACE"


def test_derive_state_naive_now_rejected() -> None:
    event = _make_event()
    with pytest.raises(ValueError, match="timezone-aware"):
        derive_state(event, now=datetime(2026, 10, 1, 12, 0))  # naive


# ---------------------------------------------------------------------------
# 3. event_to_context — mapping champ à champ
# ---------------------------------------------------------------------------
def test_event_to_context_maps_all_fields() -> None:
    event = _make_event(round=5, has_sprint=True)
    now = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
    ctx = event_to_context(event, now=now)

    assert ctx.season == event.season
    assert ctx.round == event.round
    assert ctx.grand_prix == event.grand_prix
    assert ctx.country == event.country
    assert ctx.circuit == event.circuit
    assert ctx.start == event.start
    assert ctx.end == event.end
    assert ctx.has_sprint == event.has_sprint
    assert ctx.race_id == event.race_id
    assert ctx.event_key == event.event_key
    assert ctx.current_state == "PRE_WEEKEND"
    assert ctx.completed_sessions == ()
    assert ctx.available_sessions == ("FP1", "SPRINT_QUALIFYING", "SPRINT", "QUALIFYING", "RACE")
    assert ctx.prediction_timestamp == now


def test_event_to_context_custom_state_and_completed() -> None:
    event = _make_event()
    now = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
    ctx = event_to_context(
        event, now=now, current_state="QUALIFYING", completed_sessions=["FP1", "FP2"]
    )
    assert ctx.current_state == "QUALIFYING"
    assert ctx.completed_sessions == ("FP1", "FP2")


def test_event_to_context_custom_prediction_timestamp() -> None:
    event = _make_event()
    now = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
    ts = datetime(2026, 10, 1, 10, 0, tzinfo=UTC)
    ctx = event_to_context(event, now=now, prediction_timestamp=ts)
    assert ctx.prediction_timestamp == ts
    assert ctx.prediction_timestamp != now


def test_event_to_context_naive_now_rejected() -> None:
    event = _make_event()
    with pytest.raises(ValueError, match="timezone-aware"):
        event_to_context(event, now=datetime(2026, 10, 1, 12, 0))


def test_event_to_context_naive_prediction_timestamp_rejected() -> None:
    event = _make_event()
    now = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
    with pytest.raises(ValueError, match="timezone-aware"):
        event_to_context(event, now=now, prediction_timestamp=datetime(2026, 10, 1, 10, 0))


def test_event_to_context_completed_not_in_available_rejected() -> None:
    event = _make_event()
    now = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
    with pytest.raises(ValidationError):
        event_to_context(event, now=now, completed_sessions=("Q",))


def test_event_to_context_frozen_and_json_roundtrip() -> None:
    event = _make_event()
    now = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
    ctx = event_to_context(event, now=now)
    with pytest.raises(ValidationError):
        ctx.round = 99  # type: ignore[misc]
    restored = RaceContext.model_validate(ctx.model_dump())
    assert restored == ctx


# ---------------------------------------------------------------------------
# 4. resolve_next_race — résolution complète avec rollover saison
# ---------------------------------------------------------------------------
def test_resolve_before_returns_first() -> None:
    cal = _make_cal(list(_make_two_events()), season=2026)
    now = datetime(2026, 9, 1, 12, 0, tzinfo=UTC)
    ctx = resolve_next_race(cal, now=now, season=2026)
    assert ctx is not None
    assert ctx.round == 18
    assert ctx.current_state == "PRE_WEEKEND"
    assert ctx.prediction_timestamp == now


def test_resolve_during_returns_current() -> None:
    cal = _make_cal(list(_make_two_events()), season=2026)
    now = datetime(2026, 10, 3, 12, 0, tzinfo=UTC)  # pendant Singapour
    ctx = resolve_next_race(cal, now=now, season=2026)
    assert ctx is not None
    assert ctx.round == 18
    assert ctx.current_state == "PRACTICE"


def test_resolve_between_returns_next() -> None:
    cal = _make_cal(list(_make_two_events()), season=2026)
    now = datetime(2026, 10, 10, 12, 0, tzinfo=UTC)  # entre Singapour et Austin
    ctx = resolve_next_race(cal, now=now, season=2026)
    assert ctx is not None
    assert ctx.round == 19


def test_resolve_after_last_returns_none() -> None:
    cal = _make_cal(list(_make_two_events()), season=2026)
    now = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
    ctx = resolve_next_race(cal, now=now, season=2026, max_season_ahead=0)
    assert ctx is None


def test_resolve_rolls_to_next_season() -> None:
    # Provider qui a 2026 fini + 2027 avec un event
    singapore, austin = _make_two_events()
    next_season = _make_event(
        season=2027,
        round=1,
        grand_prix="Bahrain Grand Prix",
        country="Bahrain",
        circuit="Bahrain International Circuit",
        start=datetime(2027, 3, 5, 12, 0, tzinfo=UTC),
        end=datetime(2027, 3, 7, 14, 0, tzinfo=UTC),
    )
    provider = InMemoryCalendarProvider((singapore, austin, next_season))
    cal = RaceCalendar(provider, data_settings=DataSettings(season=2026))
    now = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
    ctx = resolve_next_race(cal, now=now, season=2026, max_season_ahead=1)
    assert ctx is not None
    assert ctx.season == 2027
    assert ctx.round == 1


def test_resolve_skips_missing_season() -> None:
    # SeasonNotFoundError sur 2026 -> continue vers 2027
    class _PartialProvider:
        def __init__(self, events: tuple[CalendarEvent, ...]) -> None:
            self.events = events

        def fetch_season(self, season: int) -> tuple[CalendarEvent, ...]:
            if season == 2026:
                raise SeasonNotFoundError("no file")
            return tuple(e for e in self.events if e.season == season)

    singapore, austin = _make_two_events()
    next_season = _make_event(
        season=2027,
        round=1,
        grand_prix="Bahrain Grand Prix",
        country="Bahrain",
        circuit="Bahrain International Circuit",
        start=datetime(2027, 3, 5, 12, 0, tzinfo=UTC),
        end=datetime(2027, 3, 7, 14, 0, tzinfo=UTC),
    )
    provider = _PartialProvider((singapore, austin, next_season))
    cal = RaceCalendar(provider, data_settings=DataSettings(season=2026))
    now = datetime(2026, 9, 1, 12, 0, tzinfo=UTC)
    ctx = resolve_next_race(cal, now=now, season=2026, max_season_ahead=1)
    assert ctx is not None
    assert ctx.season == 2027


def test_resolve_naive_now_rejected() -> None:
    cal = _make_cal(list(_make_two_events()), season=2026)
    with pytest.raises(ValueError, match="timezone-aware"):
        resolve_next_race(cal, now=datetime(2026, 10, 1, 12, 0), season=2026)


def test_resolve_negative_max_season_ahead_rejected() -> None:
    cal = _make_cal(list(_make_two_events()), season=2026)
    with pytest.raises(ValueError, match="max_season_ahead must be >= 0"):
        resolve_next_race(cal, season=2026, max_season_ahead=-1)


def test_resolve_default_now_and_season_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("F1_DATA__SEASON", "2026")
    get_settings.cache_clear()
    cal = _make_cal(list(_make_two_events()), season=2026)
    # now fixe dans le passé pour éviter la dépendance à l'heure réelle
    now = datetime(2026, 9, 1, 12, 0, tzinfo=UTC)
    ctx = resolve_next_race(cal, now=now)
    assert ctx is not None
    assert ctx.season == 2026
