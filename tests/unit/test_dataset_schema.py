from datetime import UTC, datetime

import pytest

from f1_predict.dataset.schema import MAIN_DATASET_ARROW_SCHEMA, MainDatasetRow, row_to_arrow_dict


def _valid_row_kwargs():
    return {
        "season": 2024,
        "round": 18,
        "driver_code": "VER",
        "driver_number": 1,
        "grand_prix": "Singapore Grand Prix",
        "country": "Singapore",
        "circuit": "Marina Bay Street Circuit",
        "race_start_utc": datetime(2024, 9, 21, 12, 0, tzinfo=UTC),
        "race_end_utc": datetime(2024, 9, 22, 14, 0, tzinfo=UTC),
        "prediction_timestamp": datetime(2024, 9, 20, 12, 0, tzinfo=UTC),
        "session_state": "PRE_RACE",
        "data_retrieved_at": datetime.now(UTC),
    }


def test_schema_valid_row():
    row = MainDatasetRow(**_valid_row_kwargs())
    assert row.pk == (2024, 18, "VER")
    assert row.driver_code == "VER"


def test_schema_driver_code_uppercase():
    kwargs = _valid_row_kwargs()
    kwargs["driver_code"] = "ver"
    row = MainDatasetRow(**kwargs)
    assert row.driver_code == "VER"


def test_schema_rejects_naive_datetime():
    kwargs = _valid_row_kwargs()
    kwargs["race_start_utc"] = datetime(2024, 1, 1)  # naïve
    with pytest.raises(ValueError, match="timezone-aware"):
        MainDatasetRow(**kwargs)


def test_schema_rejects_invalid_session_state():
    kwargs = _valid_row_kwargs()
    kwargs["session_state"] = "INVALID"
    with pytest.raises(ValueError, match="Invalid session_state"):
        MainDatasetRow(**kwargs)


def test_schema_target_coherence_dnf_excludes_position():
    kwargs = _valid_row_kwargs()
    kwargs["session_state"] = "POST_RACE"
    kwargs["finishing_position"] = 5
    kwargs["dnf"] = True
    with pytest.raises(ValueError, match="finishing_position set but dnf=True"):
        MainDatasetRow(**kwargs)


def test_schema_target_coherence_dns_excludes_position():
    kwargs = _valid_row_kwargs()
    kwargs["session_state"] = "POST_RACE"
    kwargs["finishing_position"] = 5
    kwargs["dns"] = True
    with pytest.raises(ValueError, match="finishing_position set but dns/dsq=True"):
        MainDatasetRow(**kwargs)


def test_schema_target_coherence_dsq_excludes_position():
    kwargs = _valid_row_kwargs()
    kwargs["session_state"] = "POST_RACE"
    kwargs["finishing_position"] = 5
    kwargs["dsq"] = True
    with pytest.raises(ValueError, match="finishing_position set but dns/dsq=True"):
        MainDatasetRow(**kwargs)


def test_schema_target_coherence_podium_required_for_top3():
    kwargs = _valid_row_kwargs()
    kwargs["session_state"] = "POST_RACE"
    kwargs["finishing_position"] = 2
    kwargs["podium"] = False
    with pytest.raises(ValueError, match="Top 3 finish requires podium=True"):
        MainDatasetRow(**kwargs)


def test_schema_target_coherence_winner_required_for_p1():
    kwargs = _valid_row_kwargs()
    kwargs["session_state"] = "POST_RACE"
    kwargs["finishing_position"] = 1
    kwargs["podium"] = True  # must be True for top 3
    kwargs["winner"] = False
    with pytest.raises(ValueError, match="P1 finish requires winner=True"):
        MainDatasetRow(**kwargs)


def test_schema_target_coherence_valid_top3():
    kwargs = _valid_row_kwargs()
    kwargs["session_state"] = "POST_RACE"
    kwargs["finishing_position"] = 2
    kwargs["podium"] = True
    kwargs["top5"] = True
    kwargs["winner"] = False
    row = MainDatasetRow(**kwargs)
    assert row.podium is True
    assert row.winner is False


def test_arrow_schema_matches_model():
    model_fields = set(MainDatasetRow.model_fields.keys())
    arrow_fields = set(MAIN_DATASET_ARROW_SCHEMA.names)
    assert model_fields.issubset(arrow_fields)


def test_row_to_arrow_dict():
    row = MainDatasetRow(**_valid_row_kwargs())
    d = row_to_arrow_dict(row)
    assert isinstance(d["fastf1_sessions_used"], list)
    assert isinstance(d["openf1_sessions_used"], list)
