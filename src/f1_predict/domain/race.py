from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from f1_predict.domain.session import SessionState


class RaceContext(BaseModel, frozen=True, extra="forbid"):
    """Contexte immuable d'un Grand Prix.

    Objet central DOMAIN-001 : tous les composants futurs (calendrier,
    features, prédiction, orchestration, API) reçoivent ce contexte au lieu
    de reconstruire ces informations eux-mêmes.
    """

    season: int = Field(ge=1950, le=2100, description="Année de la saison")
    round: int = Field(ge=1, le=30, description="Numéro du Grand Prix dans la saison")
    grand_prix: str = Field(min_length=1, description="Nom du Grand Prix")
    country: str = Field(min_length=1, description="Pays du Grand Prix")
    circuit: str = Field(min_length=1, description="Nom du circuit")
    start: datetime
    end: datetime
    has_sprint: bool = False
    current_state: SessionState = SessionState.PRE_WEEKEND
    completed_sessions: tuple[str, ...] = ()
    available_sessions: tuple[str, ...] = ()
    prediction_timestamp: datetime

    @field_validator("grand_prix", "country", "circuit", mode="before")
    @classmethod
    def _strip_non_empty(cls, v: Any) -> Any:
        if isinstance(v, str):
            stripped = v.strip()
            if not stripped:
                raise ValueError("must be non-empty")
            return stripped
        return v

    @field_validator("current_state", mode="before")
    @classmethod
    def _coerce_state(cls, v: Any) -> SessionState:
        return SessionState.from_str(v)

    @field_validator("start", "end", "prediction_timestamp")
    @classmethod
    def _ensure_aware(cls, v: datetime) -> datetime:
        if isinstance(v, datetime) and v.tzinfo is None:
            raise ValueError("must be timezone-aware")
        return v

    @model_validator(mode="after")
    def _check_coherence(self) -> RaceContext:
        if self.start >= self.end:
            raise ValueError("start must be before end")
        extra = set(self.completed_sessions) - set(self.available_sessions)
        if extra:
            raise ValueError(f"completed_sessions not in available_sessions: {sorted(extra)}")
        return self

    @property
    def race_id(self) -> str:
        """Identifiant compact ``season-round`` zéro-paddé, ex. ``2026-18``."""
        return f"{self.season}-{self.round:02d}"

    @property
    def event_key(self) -> str:
        """Slug stable pour filesystem, ex. ``2026-singapore-grand-prix``."""
        slug = self.grand_prix.strip().lower().replace(" ", "-")
        slug = re.sub(r"[^a-z0-9-]", "", slug)
        slug = re.sub(r"-+", "-", slug).strip("-")
        return f"{self.season}-{slug}"

    @property
    def duration_days(self) -> int:
        """Durée du week-end en jours calendaires (bornes incluses)."""
        return (self.end.date() - self.start.date()).days + 1

    @property
    def is_sprint_weekend(self) -> bool:
        """Alias lisible de ``has_sprint`` pour le futur routeur."""
        return self.has_sprint

    def with_state(self, new_state: str | SessionState) -> RaceContext:
        """Retourne une copie validée avec un nouvel état (frozen respecté)."""
        data = self.model_dump()
        data["current_state"] = new_state
        return type(self).model_validate(data)

    def with_prediction_timestamp(self, ts: datetime) -> RaceContext:
        """Retourne une copie validée avec un nouveau timestamp."""
        data = self.model_dump()
        data["prediction_timestamp"] = ts
        return type(self).model_validate(data)

    def to_log_dict(self) -> dict[str, Any]:
        return {
            "season": self.season,
            "round": self.round,
            "race_id": self.race_id,
            "grand_prix": self.grand_prix,
            "current_state": self.current_state.value,
            "has_sprint": self.has_sprint,
            "n_completed": len(self.completed_sessions),
            "n_available": len(self.available_sessions),
            "prediction_timestamp": self.prediction_timestamp.isoformat(),
        }
