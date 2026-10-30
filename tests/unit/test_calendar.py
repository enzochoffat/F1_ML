"""DATA-001 — Tests du client calendrier (RaceCalendar + providers)."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pandas as pd
import pytest
from pydantic import ValidationError

from f1_predict.config import get_settings, reset_logging
from f1_predict.config.settings import DataSettings
from f1_predict.data import (
    CachedCalendarProvider,
    CalendarError,
    CalendarEvent,
    CalendarUnavailableError,
    FastF1CalendarProvider,
    InMemoryCalendarProvider,
    RaceCalendar,
    RaceNotFoundError,
    SeasonNotFoundError,
    StaticCalendarProvider,
)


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
# 1. Tri + immuabilité
# ---------------------------------------------------------------------------
def test_season_sorted_and_frozen() -> None:
    singapore, austin = _make_two_events()
    cal = _make_cal([austin, singapore])  # ordre inversé volontaire
    events = cal.get_season_calendar(2026)
    assert [e.round for e in events] == [18, 19]
    assert isinstance(events, tuple)

    with pytest.raises(ValidationError):
        singapore.round = 99  # type: ignore[misc]

    with pytest.raises(ValidationError):
        CalendarEvent(**{**singapore.model_dump(), "extra_field": "x"})  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# 2. Validateurs CalendarEvent
# ---------------------------------------------------------------------------
def test_season_bounds() -> None:
    with pytest.raises(ValidationError):
        _make_event(season=1949)
    with pytest.raises(ValidationError):
        _make_event(season=2101)
    assert _make_event(season=1950).season == 1950
    assert _make_event(season=2100).season == 2100


def test_round_bounds() -> None:
    with pytest.raises(ValidationError):
        _make_event(round=0)
    with pytest.raises(ValidationError):
        _make_event(round=31)


@pytest.mark.parametrize("field", ["grand_prix", "country", "circuit", "event_format"])
def test_empty_strings_rejected(field: str) -> None:
    with pytest.raises(ValidationError):
        _make_event(**{field: "  "})


def test_strip_applied() -> None:
    assert _make_event(grand_prix="  Singapore Grand Prix  ").grand_prix == "Singapore Grand Prix"


@pytest.mark.parametrize("field", ["start", "end"])
def test_naive_datetime_rejected(field: str) -> None:
    with pytest.raises(ValidationError, match="timezone-aware"):
        _make_event(**{field: datetime(2026, 10, 1, 12, 0)})


def test_start_after_end_rejected() -> None:
    with pytest.raises(ValidationError, match="start must be before end"):
        _make_event(
            start=datetime(2026, 10, 5, tzinfo=UTC),
            end=datetime(2026, 10, 4, tzinfo=UTC),
        )
    with pytest.raises(ValidationError, match="start must be before end"):
        _make_event(
            start=datetime(2026, 10, 4, 14, 0, tzinfo=UTC),
            end=datetime(2026, 10, 4, 14, 0, tzinfo=UTC),
        )


def test_invalid_season_resolve_rejected() -> None:
    cal = _make_cal(list(_make_two_events()))
    with pytest.raises(ValueError, match="Invalid season"):
        cal.get_season_calendar(1949)
    bad = RaceCalendar(
        InMemoryCalendarProvider(list(_make_two_events())),
        data_settings=DataSettings(season=1949),
    )
    with pytest.raises(ValueError, match="Invalid season"):
        bad.get_season_calendar()


# ---------------------------------------------------------------------------
# 3. race_id / event_key / duration
# ---------------------------------------------------------------------------
def test_race_id_event_key_duration() -> None:
    e = _make_event()
    assert e.race_id == "2026-18"
    assert _make_event(round=5).race_id == "2026-05"
    assert e.event_key == "2026-singapore-grand-prix"
    assert e.duration_days == 3
    _, austin = _make_two_events()
    assert austin.event_key == "2026-united-states-grand-prix"


# ---------------------------------------------------------------------------
# 4. get_race par round et slug
# ---------------------------------------------------------------------------
def test_get_race_by_round_and_slug() -> None:
    cal = _make_cal(list(_make_two_events()))
    assert cal.get_race(2026, 18).grand_prix == "Singapore Grand Prix"
    assert cal.get_race(2026, "18").round == 18
    assert cal.get_race(2026, "singapore").round == 18
    assert cal.get_race(2026, "Singapore Grand Prix").round == 18
    assert cal.get_race(2026, "SINGAPORE").round == 18
    assert cal.get_race(2026, "singapore_grand_prix").round == 18
    assert cal.get_race(2026, "united-states").round == 19


def test_get_race_not_found() -> None:
    cal = _make_cal(list(_make_two_events()))
    with pytest.raises(RaceNotFoundError):
        cal.get_race(2026, 99)
    with pytest.raises(RaceNotFoundError):
        cal.get_race(2026, "99")
    with pytest.raises(RaceNotFoundError):
        cal.get_race(2026, "monza")
    with pytest.raises(RaceNotFoundError, match="Empty race identifier"):
        cal.get_race(2026, "   ")
    # "grand-prix" matche les 2 events -> ambigu -> rejeté (0 ou 2 != 1)
    with pytest.raises(RaceNotFoundError):
        cal.get_race(2026, "grand-prix")


# ---------------------------------------------------------------------------
# 5. get_next_race : avant / pendant / entre / après + now naïf
# ---------------------------------------------------------------------------
def test_get_next_race() -> None:
    cal = _make_cal(list(_make_two_events()))
    before = datetime(2026, 9, 1, 12, 0, tzinfo=UTC)
    assert cal.get_next_race(2026, now=before) is not None
    assert cal.get_next_race(2026, now=before).round == 18  # type: ignore[union-attr]

    during = datetime(2026, 10, 3, 12, 0, tzinfo=UTC)  # pendant Singapour (end >= now)
    assert cal.get_next_race(2026, now=during).round == 18  # type: ignore[union-attr]

    between = datetime(2026, 10, 10, 12, 0, tzinfo=UTC)  # après Singapour, avant Austin
    assert cal.get_next_race(2026, now=between).round == 19  # type: ignore[union-attr]

    after = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
    assert cal.get_next_race(2026, now=after) is None

    with pytest.raises(ValueError, match="timezone-aware"):
        cal.get_next_race(2026, now=datetime(2026, 10, 1, 12, 0))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 6. Saison vide + saisons mélangées + doublon round
# ---------------------------------------------------------------------------
def test_empty_season() -> None:
    cal = _make_cal([])
    with pytest.raises(SeasonNotFoundError):
        cal.get_season_calendar(2026)
    with pytest.raises(SeasonNotFoundError):
        cal.get_race(2026, 18)


def test_mixed_seasons_rejected() -> None:
    class _BadProvider:
        def fetch_season(self, season: int) -> tuple[CalendarEvent, ...]:
            return (_make_event(season=2025),)

    cal = RaceCalendar(_BadProvider(), data_settings=DataSettings(season=2026))
    with pytest.raises(CalendarError, match="Mixed seasons"):
        cal.get_season_calendar(2026)


def test_duplicate_round_rejected() -> None:
    cal = _make_cal([_make_event(), _make_event()])  # même round 18 deux fois
    with pytest.raises(CalendarError, match="Duplicate round"):
        cal.get_season_calendar(2026)


# ---------------------------------------------------------------------------
# 7. Static fallback : roundtrip + fichiers manquant / corrompu / vide
# ---------------------------------------------------------------------------
def test_static_fallback_roundtrip(tmp_path: Path) -> None:
    singapore, austin = _make_two_events()
    season_dir = tmp_path / "2026"
    season_dir.mkdir()
    (season_dir / "calendar.json").write_text(
        json.dumps([e.model_dump(mode="json") for e in (singapore, austin)], indent=2),
        encoding="utf-8",
    )
    provider = StaticCalendarProvider(tmp_path)
    events = provider.fetch_season(2026)
    assert tuple(events) == (singapore, austin)

    cal = RaceCalendar(provider, data_settings=DataSettings(season=2026))
    assert [e.round for e in cal.get_season_calendar(2026)] == [18, 19]


def test_static_missing_file(tmp_path: Path) -> None:
    with pytest.raises(SeasonNotFoundError):
        StaticCalendarProvider(tmp_path).fetch_season(2026)


def test_static_invalid_json(tmp_path: Path) -> None:
    season_dir = tmp_path / "2026"
    season_dir.mkdir()
    (season_dir / "calendar.json").write_text("{ invalide", encoding="utf-8")
    with pytest.raises(CalendarUnavailableError, match="Invalid JSON"):
        StaticCalendarProvider(tmp_path).fetch_season(2026)


def test_static_empty_list(tmp_path: Path) -> None:
    season_dir = tmp_path / "2026"
    season_dir.mkdir()
    (season_dir / "calendar.json").write_text("[]", encoding="utf-8")
    with pytest.raises(SeasonNotFoundError, match="Empty"):
        StaticCalendarProvider(tmp_path).fetch_season(2026)


def test_static_invalid_event(tmp_path: Path) -> None:
    season_dir = tmp_path / "2026"
    season_dir.mkdir()
    (season_dir / "calendar.json").write_text(
        json.dumps([{"season": 2026, "round": 99}]),
        encoding="utf-8",
    )
    with pytest.raises(CalendarUnavailableError, match="Invalid events"):
        StaticCalendarProvider(tmp_path).fetch_season(2026)


# ---------------------------------------------------------------------------
# 8. Cached décorateur : miss -> hit, TTL expiré, cache corrompu
# ---------------------------------------------------------------------------
class _CountingProvider:
    def __init__(self, events: tuple[CalendarEvent, ...]) -> None:
        self.events = events
        self.calls = 0

    def fetch_season(self, season: int) -> tuple[CalendarEvent, ...]:
        self.calls += 1
        return tuple(e for e in self.events if e.season == season)


def test_cached_hit_miss(tmp_path: Path) -> None:
    inner = _CountingProvider(_make_two_events())
    cached = CachedCalendarProvider(inner, tmp_path / "cache", ttl_hours=24.0)

    first = cached.fetch_season(2026)
    assert inner.calls == 1
    assert [e.round for e in first] == [18, 19]
    assert (tmp_path / "cache" / "calendar-2026.json").exists()

    second = cached.fetch_season(2026)
    assert inner.calls == 1  # hit : inner non rappelé
    assert second == first


def test_cached_ttl_expired_forces_miss(tmp_path: Path) -> None:
    inner = _CountingProvider(_make_two_events())
    cached = CachedCalendarProvider(inner, tmp_path / "cache", ttl_hours=0.0)
    cached.fetch_season(2026)
    assert inner.calls == 1
    cached.fetch_season(2026)  # ttl=0 -> toujours miss
    assert inner.calls == 2


def test_cached_corrupt_recovers(tmp_path: Path) -> None:
    inner = _CountingProvider(_make_two_events())
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "calendar-2026.json").write_text("{ corrompu", encoding="utf-8")
    cached = CachedCalendarProvider(inner, cache_dir, ttl_hours=24.0)
    events = cached.fetch_season(2026)  # doit ignorer le cache et refetch
    assert inner.calls == 1
    assert [e.round for e in events] == [18, 19]


# ---------------------------------------------------------------------------
# 9. JSON roundtrip + to_log_dict (garde-fou typo "season")
# ---------------------------------------------------------------------------
def test_json_roundtrip() -> None:
    e = _make_event()
    assert CalendarEvent.model_validate(e.model_dump()) == e
    assert CalendarEvent.model_validate_json(e.model_dump_json()) == e


def test_to_log_dict() -> None:
    logged = _make_event().to_log_dict()
    assert logged["season"] == 2026
    assert "seanson" not in logged  # régression typo
    assert logged["round"] == 18
    assert logged["race_id"] == "2026-18"
    assert logged["event_key"] == "2026-singapore-grand-prix"
    assert logged["grand_prix"] == "Singapore Grand Prix"
    assert logged["has_sprint"] is False
    assert logged["start"] == "2026-10-02T12:00:00+00:00"
    assert logged["end"] == "2026-10-04T14:00:00+00:00"


# ---------------------------------------------------------------------------
# 10. Provider FastF1 (DATA-003) mocké + saison par défaut via settings
# ---------------------------------------------------------------------------
def test_fastf1_calendar_provider_mapping(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Le calendrier FastF1 est converti en CalendarEvent (sans réseau)."""
    fake_ff = MagicMock()
    fake_ff.get_event_schedule.return_value = pd.DataFrame(
        [
            {
                "RoundNumber": 18,
                "EventName": "Singapore Grand Prix",
                "Country": "Singapore",
                "Location": "Singapore",
                "EventFormat": "conventional",
                "Session1Date": pd.Timestamp("2026-10-02 20:30:00+08:00"),
                "Session5Date": pd.Timestamp("2026-10-04 22:00:00+08:00"),
            },
            {
                "RoundNumber": 19,
                "EventName": "United States Grand Prix",
                "Country": "United States",
                "Location": "Austin",
                "EventFormat": "sprint",
                "Session1Date": pd.Timestamp("2026-10-16 12:00:00-05:00"),
                "Session5Date": pd.Timestamp("2026-10-18 14:00:00-05:00"),
            },
        ]
    )
    monkeypatch.setattr("f1_predict.data.fastf1_client.fastf1", fake_ff)

    provider = FastF1CalendarProvider(cache_dir=tmp_path / "cache", cache_enabled=False)
    events = provider.fetch_season(2026)

    fake_ff.get_event_schedule.assert_called_once_with(2026, include_testing=False)
    assert [e.round for e in events] == [18, 19]
    singapore, austin = events
    assert singapore.grand_prix == "Singapore Grand Prix"
    assert singapore.country == "Singapore"
    assert singapore.circuit == "Singapore"
    assert singapore.has_sprint is False
    assert singapore.event_format == "conventional"
    # 2026-10-02 20:30+08:00 -> 12:30 UTC (cohérent avec _make_event)
    assert singapore.start == datetime(2026, 10, 2, 12, 30, tzinfo=UTC)
    assert singapore.end == datetime(2026, 10, 4, 14, 0, tzinfo=UTC)
    assert austin.has_sprint is True
    assert austin.event_format == "sprint"


def test_default_season_from_settings() -> None:
    cal = _make_cal(list(_make_two_events()), season=2026)
    assert [e.round for e in cal.get_season_calendar()] == [18, 19]
    assert cal.get_next_race(now=datetime(2026, 9, 1, tzinfo=UTC)).round == 18  # type: ignore[union-attr]


def test_default_season_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("F1_DATA__SEASON", "2026")
    get_settings.cache_clear()
    cal = RaceCalendar(InMemoryCalendarProvider(list(_make_two_events())))
    assert [e.round for e in cal.get_season_calendar()] == [18, 19]
