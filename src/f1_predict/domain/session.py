from __future__ import annotations

from enum import StrEnum


class SessionState(StrEnum):
    """État du week-end de course."""

    PRE_WEEKEND = "PRE_WEEKEND"  # avant toute session
    PRACTICE = "PRACTICE"  # sessions d'essais libres, numéro inconnu (fallback)
    FP1 = "FP1"  # première session d'essais libres
    FP2 = "FP2"  # deuxième session d'essais libres
    FP3 = "FP3"  # troisième session d'essais libres
    SPRINT_QUALIFYING = "SPRINT_QUALIFYING"  # qualification du sprint
    SPRINT = "SPRINT"  # course sprint
    QUALIFYING = "QUALIFYING"  # qualification du Grand Prix
    PRE_RACE = "PRE_RACE"  # après la qualification, avant la course
    POST_RACE = "POST_RACE"  # après la course

    def __str__(self) -> str:
        return self.value

    @classmethod
    def default(cls) -> SessionState:
        return cls.PRE_WEEKEND

    @classmethod
    def from_str(cls, value: object) -> SessionState:
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            valid = [s.value for s in cls]
            raise ValueError(f"Invalid SessionState: {value!r}. Expected one of {valid}")
        key = value.strip().upper().replace(" ", "_").replace("-", "_")
        try:
            return cls[key]
        except KeyError:
            valid = [s.value for s in cls]
            raise ValueError(f"Invalid SessionState: {value!r}. Expected one of {valid}") from None

    @classmethod
    def ordered(cls) -> tuple[SessionState, ...]:
        return tuple(cls)

    @property
    def is_pre_weekend(self) -> bool:
        return self is SessionState.PRE_WEEKEND

    @property
    def is_terminal(self) -> bool:
        return self is SessionState.POST_RACE

    @property
    def is_practice(self) -> bool:
        return self in (
            SessionState.PRACTICE,
            SessionState.FP1,
            SessionState.FP2,
            SessionState.FP3,
        )

    @property
    def is_sprint_related(self) -> bool:
        return self in (SessionState.SPRINT_QUALIFYING, SessionState.SPRINT)
