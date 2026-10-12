"""DOMAIN-001 — Tests de RaceContext (objet central immuable)."""

from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from f1_predict.domain import RaceContext


def _make_ctx(**overrides: Any) -> RaceContext:
    """Fabrique un contexte valide avec des datetimes UTC fixes (reproductible)."""
    base: dict[str, Any] = {
        "season": 2026,
        "round": 18,
        "grand_prix": "Singapore Grand Prix",
        "country": "Singapore",
        "circuit": "Marina Bay Street Circuit",
        "start": datetime(2026, 10, 2, 12, 0, tzinfo=UTC),
        "end": datetime(2026, 10, 4, 14, 0, tzinfo=UTC),
        "has_sprint": False,
        "current_state": "PRE_WEEKEND",
        "completed_sessions": (),
        "available_sessions": ("FP1", "FP2", "FP3", "QUALIFYING", "RACE"),
        "prediction_timestamp": datetime(2026, 10, 1, 12, 0, tzinfo=UTC),
    }
    base.update(overrides)
    return RaceContext(**base)


def test_build_minimal_ok() -> None:
    ctx = _make_ctx()
    assert ctx.season == 2026
    assert ctx.round == 18
    assert ctx.grand_prix == "Singapore Grand Prix"
    assert ctx.country == "Singapore"
    assert ctx.circuit == "Marina Bay Street Circuit"
    assert ctx.has_sprint is False
    assert ctx.current_state == "PRE_WEEKEND"
    assert ctx.completed_sessions == ()
    assert ctx.available_sessions == ("FP1", "FP2", "FP3", "QUALIFYING", "RACE")


def test_defaults() -> None:
    ctx = _make_ctx(
        has_sprint=False,
        completed_sessions=(),
        available_sessions=(),
    )
    assert ctx.has_sprint is False
    assert ctx.current_state == "PRE_WEEKEND"
    assert ctx.completed_sessions == ()
    assert ctx.available_sessions == ()


def test_frozen() -> None:
    ctx = _make_ctx()
    with pytest.raises(ValidationError):
        ctx.round = 99  # type: ignore[misc]


def test_season_bounds() -> None:
    with pytest.raises(ValidationError):
        _make_ctx(season=1949)
    with pytest.raises(ValidationError):
        _make_ctx(season=2101)
    assert _make_ctx(season=1950).season == 1950
    assert _make_ctx(season=2026).season == 2026


def test_round_bounds() -> None:
    with pytest.raises(ValidationError):
        _make_ctx(round=0)
    with pytest.raises(ValidationError):
        _make_ctx(round=31)


@pytest.mark.parametrize("field", ["grand_prix", "country", "circuit", "current_state"])
def test_empty_strings_rejected(field: str) -> None:
    with pytest.raises(ValidationError):
        _make_ctx(**{field: "  "})


def test_strip_applied() -> None:
    ctx = _make_ctx(grand_prix="  Singapore Grand Prix  ")
    assert ctx.grand_prix == "Singapore Grand Prix"


@pytest.mark.parametrize("field", ["start", "end", "prediction_timestamp"])
def test_naive_datetime_rejected(field: str) -> None:
    with pytest.raises(ValidationError, match="timezone-aware"):
        _make_ctx(**{field: datetime(2026, 10, 1, 12, 0)})


def test_start_after_end_rejected() -> None:
    with pytest.raises(ValidationError, match="start must be before end"):
        _make_ctx(
            start=datetime(2026, 10, 5, tzinfo=UTC),
            end=datetime(2026, 10, 4, tzinfo=UTC),
        )
    with pytest.raises(ValidationError, match="start must be before end"):
        _make_ctx(
            start=datetime(2026, 10, 4, 14, 0, tzinfo=UTC),
            end=datetime(2026, 10, 4, 14, 0, tzinfo=UTC),
        )


def test_completed_not_in_available_rejected() -> None:
    with pytest.raises(ValidationError, match="Q"):
        _make_ctx(
            completed_sessions=("Q",),
            available_sessions=("FP1",),
        )


def test_race_id_format() -> None:
    assert _make_ctx(season=2026, round=5).race_id == "2026-05"
    assert _make_ctx(season=2026, round=18).race_id == "2026-18"


def test_event_key_format() -> None:
    assert _make_ctx(season=2026).event_key == "2026-singapore-grand-prix"


def test_duration_days() -> None:
    assert _make_ctx().duration_days == 3


def test_is_sprint_weekend() -> None:
    assert _make_ctx(has_sprint=False).is_sprint_weekend is False
    assert _make_ctx(has_sprint=True).is_sprint_weekend is True


def test_with_state_returns_new() -> None:
    ctx = _make_ctx()
    updated = ctx.with_state("QUALIFYING")
    assert updated.current_state == "QUALIFYING"
    assert ctx.current_state == "PRE_WEEKEND"
    assert updated.race_id == ctx.race_id


def test_with_state_invalid_rejected() -> None:
    ctx = _make_ctx()
    with pytest.raises(ValidationError):
        ctx.with_state("   ")


def test_with_prediction_timestamp() -> None:
    ctx = _make_ctx()
    new_ts = datetime(2026, 10, 2, 8, 0, tzinfo=UTC)
    updated = ctx.with_prediction_timestamp(new_ts)
    assert updated.prediction_timestamp == new_ts
    assert ctx.prediction_timestamp != new_ts
    with pytest.raises(ValidationError, match="timezone-aware"):
        ctx.with_prediction_timestamp(datetime(2026, 10, 2, 8, 0))


def test_list_coerced_to_tuple() -> None:
    ctx = _make_ctx(completed_sessions=["FP1"], available_sessions=["FP1", "FP2"])  # type: ignore[arg-type]
    assert ctx.completed_sessions == ("FP1",)
    assert isinstance(ctx.completed_sessions, tuple)


def test_json_roundtrip() -> None:
    ctx = _make_ctx(completed_sessions=("FP1",))
    restored = RaceContext.model_validate(ctx.model_dump())
    assert restored == ctx
    reparsed = RaceContext.model_validate_json(ctx.model_dump_json())
    assert reparsed == ctx


def test_to_log_dict() -> None:
    ctx = _make_ctx()
    logged = ctx.to_log_dict()
    assert logged["season"] == 2026
    assert logged["round"] == 18
    assert logged["race_id"] == "2026-18"
    assert logged["grand_prix"] == "Singapore Grand Prix"
    assert logged["current_state"] == "PRE_WEEKEND"
    assert logged["has_sprint"] is False
    assert logged["n_completed"] == 0
    assert logged["n_available"] == 5
    assert logged["prediction_timestamp"] == "2026-10-01T12:00:00+00:00"
    assert isinstance(logged["prediction_timestamp"], str)


def test_extra_forbidden() -> None:
    with pytest.raises(ValidationError):
        _make_ctx(foo="bar")  # type: ignore[call-arg]
