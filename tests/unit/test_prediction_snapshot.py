"""DOMAIN-003 — Tests de PredictionSnapshot (objet immuable)."""

import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from f1_predict.domain import PredictionSnapshot
from f1_predict.domain.session import SessionState


def _make_snapshot(**overrides: Any) -> PredictionSnapshot:
    """Fabrique un snapshot valide avec des valeurs fixes (reproductible)."""
    base: dict[str, Any] = {
        "race_id": "2026-18",
        "timestamp": datetime(2026, 10, 1, 12, 0, tzinfo=UTC),
        "state": "QUALIFYING",
        "model_name": "xgboost",
        "model_version": "1.0.0",
        "feature_version": "features_v1",
        "dataset_version": "dataset_v1",
        "mlflow_run_id": None,
        "confidence": 0.72,
        "predictions": {"VER": 1, "NOR": 2, "LEC": 3},
        "probabilities": {"VER": 0.5, "NOR": 0.3, "LEC": 0.2},
    }
    base.update(overrides)
    return PredictionSnapshot(**base)


def test_build_minimal_ok() -> None:
    snap = _make_snapshot()
    assert snap.race_id == "2026-18"
    assert snap.model_name == "xgboost"
    assert snap.model_version == "1.0.0"
    assert snap.feature_version == "features_v1"
    assert snap.dataset_version == "dataset_v1"
    assert snap.mlflow_run_id is None
    assert snap.confidence == 0.72
    assert snap.predictions == {"VER": 1, "NOR": 2, "LEC": 3}
    assert snap.probabilities == {"VER": 0.5, "NOR": 0.3, "LEC": 0.2}
    assert snap.state is SessionState.QUALIFYING


def test_prediction_id_auto_generated_unique_valid() -> None:
    a = _make_snapshot()
    b = _make_snapshot()
    assert isinstance(a.prediction_id, str)
    assert isinstance(b.prediction_id, str)
    assert a.prediction_id != b.prediction_id
    uuid.UUID(a.prediction_id)
    uuid.UUID(b.prediction_id)


def test_prediction_id_explicit_ok() -> None:
    pid = str(uuid.uuid4())
    snap = _make_snapshot(prediction_id=pid)
    assert snap.prediction_id == pid


@pytest.mark.parametrize("bad", ["not-a-uuid", "  ", "", 123, None])
def test_prediction_id_invalid_rejected(bad: Any) -> None:
    with pytest.raises(ValidationError):
        _make_snapshot(prediction_id=bad)


def test_frozen() -> None:
    snap = _make_snapshot()
    with pytest.raises(ValidationError):
        snap.confidence = 0.9  # type: ignore[misc]


def test_extra_forbidden() -> None:
    with pytest.raises(ValidationError):
        _make_snapshot(foo="bar")  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "field", ["model_name", "model_version", "feature_version", "dataset_version"]
)
def test_empty_strings_rejected(field: str) -> None:
    with pytest.raises(ValidationError):
        _make_snapshot(**{field: "  "})


def test_strip_applied() -> None:
    snap = _make_snapshot(model_name="  xgboost  ", race_id="  2026-18  ")
    assert snap.model_name == "xgboost"
    assert snap.race_id == "2026-18"


def test_keys_normalized_upper_stripped() -> None:
    snap = _make_snapshot(
        predictions={" ver ": 1, "nor": 2, "LEC ": 3},
        probabilities={"ver": 0.5, " NOR ": 0.3, "lec": 0.2},
    )
    assert snap.predictions == {"VER": 1, "NOR": 2, "LEC": 3}
    assert set(snap.probabilities) == {"VER", "NOR", "LEC"}


def test_duplicate_after_normalization_rejected() -> None:
    with pytest.raises(ValidationError, match="duplicate"):
        _make_snapshot(
            predictions={"ver": 1, " VER ": 2, "LEC": 3},
            probabilities={"VER": 0.5, "NOR": 0.3, "LEC": 0.2},
        )


@pytest.mark.parametrize("bad", ["2026-8", "singapore", "", "  ", "26-18", "2026-188", 123, None])
def test_race_id_format_ko(bad: Any) -> None:
    with pytest.raises(ValidationError):
        _make_snapshot(race_id=bad)


def test_naive_timestamp_rejected() -> None:
    with pytest.raises(ValidationError, match="timezone-aware"):
        _make_snapshot(timestamp=datetime(2026, 10, 1, 12, 0))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("QUALIFYING", SessionState.QUALIFYING),
        ("qualifying", SessionState.QUALIFYING),
        ("  FP1  ", SessionState.FP1),
        (SessionState.PRE_RACE, SessionState.PRE_RACE),
    ],
)
def test_state_coercion(raw: Any, expected: SessionState) -> None:
    assert _make_snapshot(state=raw).state is expected


@pytest.mark.parametrize("bad", ["FP4", "  ", "UNKNOWN", "Q"])
def test_state_bad_rejected(bad: str) -> None:
    with pytest.raises(ValidationError):
        _make_snapshot(state=bad)


def test_mlflow_default_none() -> None:
    assert _make_snapshot().mlflow_run_id is None


def test_mlflow_valid_and_stripped() -> None:
    assert _make_snapshot(mlflow_run_id="  abc123  ").mlflow_run_id == "abc123"


@pytest.mark.parametrize("bad", ["", "   "])
def test_mlflow_blank_rejected(bad: str) -> None:
    with pytest.raises(ValidationError):
        _make_snapshot(mlflow_run_id=bad)


@pytest.mark.parametrize(
    "bad_predictions",
    [
        {},
        [],
        "VER",
        None,
        {"VER": 0, "NOR": 2},
        {"VER": 31, "NOR": 1},
        {"VER": 1, "NOR": 3},
        {"VER": 1, "NOR": 1, "LEC": 2},
        {"VER": 1.5, "NOR": 2},
        {"VER": True, "NOR": 1},
        {"": 1, "NOR": 2},
        {"   ": 1, "NOR": 2},
        {123: 1, "NOR": 2},
    ],
)
def test_predictions_invalid_rejected(bad_predictions: Any) -> None:
    with pytest.raises(ValidationError):
        _make_snapshot(
            predictions=bad_predictions,
            probabilities={"VER": 0.5, "NOR": 0.3, "LEC": 0.2}
            if isinstance(bad_predictions, dict) and set(bad_predictions) != {"VER", "NOR", "LEC"}
            else {"VER": 1.0},
        )


def test_predictions_too_many_rejected() -> None:
    preds = {f"D{i:02d}": i + 1 for i in range(31)}
    probas = dict.fromkeys(preds, 1.0 / 31)
    with pytest.raises(ValidationError):
        _make_snapshot(predictions=preds, probabilities=probas)


@pytest.mark.parametrize(
    "bad_probas",
    [
        {},
        {"VER": True, "NOR": 0.5, "LEC": 0.5},
        {"VER": -0.1, "NOR": 0.6, "LEC": 0.5},
        {"VER": 1.5, "NOR": 0.0, "LEC": 0.0},
        {"VER": float("nan"), "NOR": 0.5, "LEC": 0.5},
        {"VER": float("inf"), "NOR": 0.5, "LEC": 0.5},
        {"": 0.5, "NOR": 0.3, "LEC": 0.2},
        {123: 0.5, "NOR": 0.3, "LEC": 0.2},
    ],
)
def test_probabilities_invalid_rejected(bad_probas: Any) -> None:
    with pytest.raises(ValidationError):
        _make_snapshot(probabilities=bad_probas)


def test_probabilities_keys_must_match() -> None:
    with pytest.raises(ValidationError, match="must match"):
        _make_snapshot(probabilities={"VER": 0.6, "NOR": 0.4})
    with pytest.raises(ValidationError, match="must match"):
        _make_snapshot(probabilities={"VER": 0.4, "NOR": 0.3, "LEC": 0.2, "PIA": 0.1})


def test_probabilities_sum_must_be_one() -> None:
    with pytest.raises(ValidationError, match="sum"):
        _make_snapshot(probabilities={"VER": 0.4, "NOR": 0.3, "LEC": 0.2})
    ok = _make_snapshot(probabilities={"VER": 0.34, "NOR": 0.33, "LEC": 0.33})
    assert abs(sum(ok.probabilities.values()) - 1.0) < 1e-6


@pytest.mark.parametrize("bad", [-0.01, 1.01, float("nan"), float("inf"), True])
def test_confidence_invalid_rejected(bad: Any) -> None:
    with pytest.raises(ValidationError):
        _make_snapshot(confidence=bad)


@pytest.mark.parametrize("good", [0.0, 1.0, 0, 1])
def test_confidence_bounds_ok(good: Any) -> None:
    assert 0.0 <= _make_snapshot(confidence=good).confidence <= 1.0


def test_derived_properties() -> None:
    snap = _make_snapshot()
    assert snap.n_drivers == 3
    assert snap.winner == "VER"
    assert snap.ordered_drivers == ("VER", "NOR", "LEC")
    assert snap.podium == ("VER", "NOR", "LEC")


def test_derived_properties_unordered_input() -> None:
    snap = _make_snapshot(
        predictions={"LEC": 3, "VER": 1, "NOR": 2},
        probabilities={"LEC": 0.2, "VER": 0.5, "NOR": 0.3},
    )
    assert snap.winner == "VER"
    assert snap.ordered_drivers == ("VER", "NOR", "LEC")


def test_probability_of() -> None:
    snap = _make_snapshot()
    assert snap.probability_of("VER") == 0.5
    assert snap.probability_of(" ver ") == 0.5
    assert snap.probability_of("nor") == 0.3
    with pytest.raises(ValueError):
        snap.probability_of("PIA")
    with pytest.raises(ValueError):
        snap.probability_of("   ")


def test_predicted_position_of() -> None:
    snap = _make_snapshot()
    assert snap.predicted_position_of("VER") == 1
    assert snap.predicted_position_of(" lec ") == 3
    with pytest.raises(ValueError):
        snap.predicted_position_of("PIA")
    with pytest.raises(ValueError):
        snap.predicted_position_of("  ")


def test_json_roundtrip() -> None:
    snap = _make_snapshot(state="FP1", mlflow_run_id="abc123")
    restored = PredictionSnapshot.model_validate(snap.model_dump())
    assert restored == snap
    assert restored.state is SessionState.FP1
    reparsed = PredictionSnapshot.model_validate_json(snap.model_dump_json())
    assert reparsed == snap
    assert reparsed.state is SessionState.FP1


def test_to_log_dict() -> None:
    snap = _make_snapshot()
    logged = snap.to_log_dict()
    assert logged["race_id"] == "2026-18"
    assert logged["state"] == "QUALIFYING"
    assert type(logged["state"]) is str
    assert logged["model_name"] == "xgboost"
    assert logged["model_version"] == "1.0.0"
    assert logged["n_drivers"] == 3
    assert logged["winner"] == "VER"
    assert logged["confidence"] == 0.72
    assert logged["mlflow_run_id"] is None
    assert isinstance(logged["prediction_id"], str)
    assert isinstance(logged["timestamp"], str)


def test_full_grid_20_drivers() -> None:
    codes = [
        "VER",
        "NOR",
        "LEC",
        "PIA",
        "RUS",
        "HAM",
        "ALO",
        "SAI",
        "STR",
        "GAS",
        "OCO",
        "TSU",
        "ALB",
        "MAG",
        "HUL",
        "BOT",
        "ZHO",
        "RIC",
        "SAR",
        "LAW",
    ]
    preds = {c: i + 1 for i, c in enumerate(codes)}
    probas = dict.fromkeys(codes, 1.0 / 20)
    snap = _make_snapshot(predictions=preds, probabilities=probas)
    assert snap.n_drivers == 20
    assert snap.winner == "VER"
    assert snap.podium == ("VER", "NOR", "LEC")
    assert snap.ordered_drivers[0] == "VER"
    assert snap.ordered_drivers[-1] == "LAW"
