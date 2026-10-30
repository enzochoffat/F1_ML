from datetime import UTC, datetime

import pytest

from f1_predict.dataset.schema import MainDatasetRow


def _valid_row_kwargs():
    return {
        "season": 2024,
        "round": 1,
        "driver_code": "VER",
        "driver_number": 1,
        "grand_prix": "Test GP",
        "country": "Test",
        "circuit": "Test Circuit",
        "race_start_utc": datetime(2024, 1, 1, tzinfo=UTC),
        "race_end_utc": datetime(2024, 1, 2, tzinfo=UTC),
        "prediction_timestamp": datetime(2024, 1, 1, tzinfo=UTC),
        "session_state": "POST_RACE",
        "data_retrieved_at": datetime.now(UTC),
    }


def test_target_dnf_excludes_position():
    kwargs = _valid_row_kwargs()
    kwargs["finishing_position"] = 5
    kwargs["dnf"] = True
    with pytest.raises(ValueError, match="finishing_position set but dnf=True"):
        MainDatasetRow(**kwargs)


def test_target_dns_excludes_position():
    kwargs = _valid_row_kwargs()
    kwargs["finishing_position"] = 5
    kwargs["dns"] = True
    with pytest.raises(ValueError, match="finishing_position set but dns/dsq=True"):
        MainDatasetRow(**kwargs)


def test_target_dsq_excludes_position():
    kwargs = _valid_row_kwargs()
    kwargs["finishing_position"] = 5
    kwargs["dsq"] = True
    with pytest.raises(ValueError, match="finishing_position set but dns/dsq=True"):
        MainDatasetRow(**kwargs)


def test_target_podium_required_for_top3():
    kwargs = _valid_row_kwargs()
    kwargs["finishing_position"] = 2
    kwargs["podium"] = False
    with pytest.raises(ValueError, match="Top 3 finish requires podium=True"):
        MainDatasetRow(**kwargs)


def test_target_winner_required_for_p1():
    kwargs = _valid_row_kwargs()
    kwargs["finishing_position"] = 1
    kwargs["podium"] = True  # must be True for top 3
    kwargs["winner"] = False
    with pytest.raises(ValueError, match="P1 finish requires winner=True"):
        MainDatasetRow(**kwargs)


def test_target_valid_top3_podium():
    kwargs = _valid_row_kwargs()
    kwargs["finishing_position"] = 3
    kwargs["podium"] = True
    kwargs["top5"] = True
    kwargs["winner"] = False
    row = MainDatasetRow(**kwargs)
    assert row.podium is True
    assert row.winner is False


def test_target_valid_winner_implies_podium_top5():
    kwargs = _valid_row_kwargs()
    kwargs["finishing_position"] = 1
    kwargs["podium"] = True
    kwargs["top5"] = True
    kwargs["winner"] = True
    row = MainDatasetRow(**kwargs)
    assert row.winner is True
    assert row.podium is True
    assert row.top5 is True


def test_target_null_for_inference():
    # Pour inférence (pas POST_RACE), target peut être null
    kwargs = _valid_row_kwargs()
    kwargs["session_state"] = "PRE_RACE"
    kwargs["finishing_position"] = None
    kwargs["dnf"] = None
    kwargs["podium"] = None
    row = MainDatasetRow(**kwargs)
    assert row.finishing_position is None
    assert row.dnf is None
