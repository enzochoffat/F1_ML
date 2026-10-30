from __future__ import annotations

import math
import re
import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from f1_predict.domain.session import SessionState


class PredictionSnapshot(BaseModel, frozen=True, extra="forbid"):
    """Snapshot immuable d'une prédiction pour un Grand Prix."""

    prediction_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()), description="Identifiant unique de la prédiction"
    )
    race_id: str = Field(description="Doit matcher RaceContext.race_id, ex 2026-18")
    timestamp: datetime = Field(description="Timestamp UTC de la prédiction")
    state: SessionState = Field(description="État du week-end de course au moment de la prédiction")
    model_name: str = Field(min_length=1, description="Nom du modèle utilisé pour la prédiction")
    model_version: str = Field(
        min_length=1, description="Version du modèle utilisé pour la prédiction"
    )
    feature_version: str = Field(
        min_length=1, description="Version des features utilisées pour la prédiction"
    )
    dataset_version: str = Field(
        min_length=1, description="Version du dataset utilisé pour la prédiction"
    )
    mlflow_run_id: str | None = Field(
        default=None, description="Identifiant du run MLflow associé à la prédiction"
    )
    confidence: float = Field(
        ge=0.0, le=1.0, description="Confiance de la prédiction (entre 0 et 1)"
    )
    predictions: dict[str, int] = Field(description="Classement prédit, ex {'VER': 1, 'NOR': 2}")
    probabilities: dict[str, float] = Field(description="Proba de victoire par pilote, somme = 1.0")

    @field_validator(
        "prediction_id",
        "model_name",
        "model_version",
        "feature_version",
        "dataset_version",
        mode="before",
    )
    @classmethod
    def _strip_non_empty(cls, v: Any) -> Any:
        if isinstance(v, str):
            stripped = v.strip()
            if not stripped:
                raise ValueError("must be non-empty")
            return stripped
        return v

    @field_validator("prediction_id", mode="before")
    @classmethod
    def _validate_prediction_id(cls, v: Any) -> Any:
        candidate = v.strip() if isinstance(v, str) else v
        try:
            uuid.UUID(candidate)
        except (ValueError, AttributeError, TypeError) as e:
            raise ValueError(f"Invalid prediction_id: {v!r}. Must be a valid UUID string.") from e
        return candidate

    @field_validator("race_id", mode="before")
    @classmethod
    def _validate_race_id(cls, v: Any) -> Any:
        if isinstance(v, str):
            stripped = v.strip()
            if not re.fullmatch(r"\d{4}-\d{2}", stripped):
                raise ValueError(f"Invalid race_id: {v!r}. Must be 'YYYY-RR', e.g., '2026-18'.")
            return stripped
        raise ValueError(f"Invalid race_id: {v!r}. Must be 'YYYY-RR', e.g., '2026-18'.")

    @field_validator("timestamp")
    @classmethod
    def _ensure_aware(cls, v: datetime) -> datetime:
        if isinstance(v, datetime) and v.tzinfo is None:
            raise ValueError("must be timezone-aware")
        return v

    @field_validator("state", mode="before")
    @classmethod
    def _coerce_state(cls, v: Any) -> SessionState:
        return SessionState.from_str(v)

    @field_validator("mlflow_run_id", mode="before")
    @classmethod
    def _validate_mlflow_run_id(cls, v: Any) -> str | None:
        if v is None:
            return None
        if isinstance(v, str):
            stripped: str = v.strip()
            if not stripped:
                raise ValueError("mlflow_run_id must be non-empty if provided")
            return stripped
        raise ValueError(f"mlflow_run_id must be a string or None, got {v!r}")

    @field_validator("confidence", mode="before")
    @classmethod
    def _validate_confidence(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("confidence must be a float between 0 and 1, not a boolean")
        if isinstance(v, (int, float)):
            f = float(v)
            if math.isnan(f) or math.isinf(f):
                raise ValueError("must be finite")
            return f
        return v

    @field_validator("predictions", mode="before")
    @classmethod
    def _normalize_predictions(cls, v: Any) -> dict[str, int]:
        if not isinstance(v, dict) or not v:
            raise ValueError("predictions must be a non-empty dictionary")
        if len(v) > 30:
            raise ValueError("predictions must not contain more than 30 entries")
        normalized: dict[str, int] = {}
        for raw_k, raw_pos in v.items():
            if not isinstance(raw_k, str):
                raise ValueError(f"driver code must be a string, got {raw_k!r}")
            k = raw_k.strip().upper()
            if not k:
                raise ValueError("driver code must be non-empty")
            if k in normalized:
                raise ValueError(f"duplicate driver code: {k!r}")
            if isinstance(raw_pos, bool) or not isinstance(raw_pos, int):
                raise ValueError(f"position must be an integer, got {raw_pos!r}")
            if not 1 <= raw_pos <= 30:
                raise ValueError(f"position must be between 1 and 30, got {raw_pos!r}")
            normalized[k] = raw_pos
        positions = sorted(normalized.values())
        if positions != list(range(1, len(positions) + 1)):
            raise ValueError(f"positions must be contiguous 1..N, got {positions}")
        return normalized

    @field_validator("probabilities", mode="before")
    @classmethod
    def _normalize_probabilities(cls, v: Any) -> dict[str, float]:
        if not isinstance(v, dict) or not v:
            raise ValueError("probabilities must be a non-empty dictionary")
        normalized: dict[str, float] = {}
        for raw_k, raw_p in v.items():
            if not isinstance(raw_k, str):
                raise ValueError(f"driver code must be a string, got {raw_k!r}")
            k = raw_k.strip().upper()
            if not k:
                raise ValueError("driver code must be non-empty")
            if k in normalized:
                raise ValueError(f"duplicate driver code: {k!r}")
            if isinstance(raw_p, bool) or not isinstance(raw_p, (int, float)):
                raise ValueError(f"probability for {k!r} must be a number, got {raw_p!r}")
            f = float(raw_p)
            if math.isnan(f) or math.isinf(f):
                raise ValueError(f"probability for {k!r} must be finite, got {raw_p!r}")
            if not 0.0 <= f <= 1.0:
                raise ValueError(f"probability for {k!r} must be between 0 and 1, got {raw_p!r}")
            normalized[k] = f
        return normalized

    @model_validator(mode="after")
    def _check_coherence(self) -> PredictionSnapshot:
        pred_keys = set(self.predictions.keys())
        proba_keys = set(self.probabilities.keys())
        if pred_keys != proba_keys:
            missing = sorted(pred_keys - proba_keys)
            extra = sorted(proba_keys - pred_keys)
            raise ValueError(f"keys must match. Missing: {missing}, extra: {extra}")
        total = sum(self.probabilities.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"sum of probabilities must be 1.0, got {total}")
        return self

    @property
    def n_drivers(self) -> int:
        """Nombre de pilotes dans la prédiction."""
        return len(self.predictions)

    @property
    def ordered_drivers(self) -> tuple[str, ...]:
        """Codes des pilotes ordonnés par position (1er, 2e, ...)."""
        return tuple(sorted(self.predictions, key=lambda k: self.predictions[k]))

    @property
    def winner(self) -> str:
        """Code du pilote prédit P1."""
        return min(self.predictions, key=lambda k: self.predictions[k])

    @property
    def podium(self) -> tuple[str, ...]:
        """Codes des pilotes prédits P1, P2, P3."""
        return self.ordered_drivers[:3]

    def probability_of(self, driver: str) -> float:
        """Proba de victoire pour un pilote (lookup insensible casse/espaces)."""
        key = driver.strip().upper()
        if not key:
            raise ValueError("driver code must be non-empty")
        try:
            return self.probabilities[key]
        except KeyError:
            raise ValueError(f"driver code {key!r} not in predictions") from None

    def predicted_position_of(self, driver: str) -> int:
        """Position prédite pour un pilote (lookup insensible casse/espaces)."""
        key = driver.strip().upper()
        if not key:
            raise ValueError("driver code must be non-empty")
        try:
            return self.predictions[key]
        except KeyError:
            raise ValueError(f"driver code {key!r} not in predictions") from None

    def to_log_dict(self) -> dict[str, Any]:
        """Dictionnaire plat pour logging structuré."""
        return {
            "prediction_id": self.prediction_id,
            "race_id": self.race_id,
            "state": self.state.value,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "feature_version": self.feature_version,
            "dataset_version": self.dataset_version,
            "mlflow_run_id": self.mlflow_run_id,
            "n_drivers": self.n_drivers,
            "winner": self.winner,
            "confidence": self.confidence,
            "timestamp": self.timestamp.isoformat(),
        }
