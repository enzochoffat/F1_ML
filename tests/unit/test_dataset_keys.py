from datetime import UTC, datetime

import pandas as pd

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
        "session_state": "PRE_WEEKEND",
        "data_retrieved_at": datetime.now(UTC),
    }


def test_pk_unique_in_dataframe():
    rows = [
        MainDatasetRow(**_valid_row_kwargs()),
        MainDatasetRow(**{**_valid_row_kwargs(), "driver_code": "NOR", "driver_number": 4}),
        MainDatasetRow(**{**_valid_row_kwargs(), "round": 2}),
    ]
    df = pd.DataFrame([r.model_dump() for r in rows])
    dup = df.duplicated(subset=["season", "round", "driver_code"]).sum()
    assert dup == 0


def test_pk_property():
    row = MainDatasetRow(**_valid_row_kwargs())
    assert row.pk == (2024, 1, "VER")
