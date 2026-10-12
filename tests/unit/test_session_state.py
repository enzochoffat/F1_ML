"""DOMAIN-002 — Tests de SessionState et intégration RaceContext."""

import json
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from f1_predict.domain import RaceContext, SessionState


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
        "current_state": SessionState.PRE_WEEKEND,
        "completed_sessions": (),
        "available_sessions": ("FP1", "FP2", "FP3", "QUALIFYING", "RACE"),
        "prediction_timestamp": datetime(2026, 10, 1, 12, 0, tzinfo=UTC),
    }
    base.update(overrides)
    return RaceContext(**base)


def test_values_exact() -> None:
    assert {s.value for s in SessionState} == {
        "PRE_WEEKEND",
        "PRACTICE",
        "FP1",
        "FP2",
        "FP3",
        "SPRINT_QUALIFYING",
        "SPRINT",
        "QUALIFYING",
        "PRE_RACE",
        "POST_RACE",
    }
    assert len(SessionState) == 10


def test_declaration_order() -> None:
    assert SessionState.ordered() == (
        SessionState.PRE_WEEKEND,
        SessionState.PRACTICE,
        SessionState.FP1,
        SessionState.FP2,
        SessionState.FP3,
        SessionState.SPRINT_QUALIFYING,
        SessionState.SPRINT,
        SessionState.QUALIFYING,
        SessionState.PRE_RACE,
        SessionState.POST_RACE,
    )
    assert SessionState.ordered()[0] is SessionState.PRE_WEEKEND
    assert SessionState.ordered()[-1] is SessionState.POST_RACE
    ordered = SessionState.ordered()
    assert ordered.index(SessionState.FP1) < ordered.index(SessionState.FP2)
    assert ordered.index(SessionState.FP2) < ordered.index(SessionState.FP3)


def test_str_behavior() -> None:
    assert SessionState.FP1 == "FP1"
    assert str(SessionState.FP1) == "FP1"
    assert f"{SessionState.QUALIFYING}" == "QUALIFYING"
    assert json.dumps({"state": SessionState.FP1}) == '{"state": "FP1"}'


def test_from_str_ok() -> None:
    assert SessionState.from_str("FP1") is SessionState.FP1
    assert SessionState.from_str("fp2") is SessionState.FP2
    assert SessionState.from_str("  qualifying  ") is SessionState.QUALIFYING
    assert SessionState.from_str("sprint-qualifying") is SessionState.SPRINT_QUALIFYING
    assert SessionState.from_str("sprint qualifying") is SessionState.SPRINT_QUALIFYING
    assert SessionState.from_str("pre_race") is SessionState.PRE_RACE
    assert SessionState.from_str(SessionState.FP3) is SessionState.FP3


@pytest.mark.parametrize("bad", ["", "  ", "FP4", "Q", "UNKNOWN", None, 123, 4.5])
def test_from_str_ko(bad: Any) -> None:
    with pytest.raises(ValueError, match="Expected one of"):
        SessionState.from_str(bad)


def test_default_is_pre_weekend() -> None:
    assert SessionState.default() is SessionState.PRE_WEEKEND


def test_is_pre_weekend() -> None:
    assert SessionState.PRE_WEEKEND.is_pre_weekend is True
    for state in SessionState:
        if state is not SessionState.PRE_WEEKEND:
            assert state.is_pre_weekend is False


def test_is_terminal() -> None:
    assert SessionState.POST_RACE.is_terminal is True
    for state in SessionState:
        if state is not SessionState.POST_RACE:
            assert state.is_terminal is False


def test_is_practice() -> None:
    for state in (
        SessionState.PRACTICE,
        SessionState.FP1,
        SessionState.FP2,
        SessionState.FP3,
    ):
        assert state.is_practice is True
    for state in (
        SessionState.PRE_WEEKEND,
        SessionState.SPRINT_QUALIFYING,
        SessionState.SPRINT,
        SessionState.QUALIFYING,
        SessionState.PRE_RACE,
        SessionState.POST_RACE,
    ):
        assert state.is_practice is False


def test_is_sprint_related() -> None:
    assert SessionState.SPRINT_QUALIFYING.is_sprint_related is True
    assert SessionState.SPRINT.is_sprint_related is True
    for state in (
        SessionState.PRE_WEEKEND,
        SessionState.PRACTICE,
        SessionState.FP1,
        SessionState.QUALIFYING,
        SessionState.PRE_RACE,
        SessionState.POST_RACE,
    ):
        assert state.is_sprint_related is False


def test_racecontext_default_state() -> None:
    ctx = _make_ctx()
    assert ctx.current_state is SessionState.PRE_WEEKEND


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("FP1", SessionState.FP1),
        ("fp1", SessionState.FP1),
        ("  FP2  ", SessionState.FP2),
        ("qualifying", SessionState.QUALIFYING),
        (SessionState.FP3, SessionState.FP3),
        (SessionState.POST_RACE, SessionState.POST_RACE),
    ],
)
def test_racecontext_accepts_str_and_enum(raw: Any, expected: SessionState) -> None:
    ctx = _make_ctx(current_state=raw)
    assert ctx.current_state is expected


@pytest.mark.parametrize("bad", ["FP4", "  ", "UNKNOWN", "Q"])
def test_racecontext_rejects_bad_state(bad: str) -> None:
    with pytest.raises(ValidationError):
        _make_ctx(current_state=bad)


def test_with_state_both_types() -> None:
    ctx = _make_ctx()
    via_str = ctx.with_state("FP1")
    assert via_str.current_state is SessionState.FP1
    assert ctx.current_state is SessionState.PRE_WEEKEND
    via_enum = ctx.with_state(SessionState.POST_RACE)
    assert via_enum.current_state is SessionState.POST_RACE
    assert ctx.current_state is SessionState.PRE_WEEKEND
    with pytest.raises(ValidationError):
        ctx.with_state("BOGUS")


def test_to_log_dict_str_pur() -> None:
    ctx = _make_ctx(current_state="FP1")
    logged = ctx.to_log_dict()
    assert logged["current_state"] == "FP1"
    assert type(logged["current_state"]) is str


def test_json_roundtrip_with_fp() -> None:
    ctx = _make_ctx(current_state=SessionState.FP1)
    restored = RaceContext.model_validate(ctx.model_dump())
    assert restored == ctx
    assert restored.current_state is SessionState.FP1
    reparsed = RaceContext.model_validate_json(ctx.model_dump_json())
    assert reparsed == ctx
    assert reparsed.current_state is SessionState.FP1
