import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import pytest

from f1_predict.dataset.io import read_dataset_partition, row_to_arrow_dict, write_dataset_partition
from f1_predict.dataset.schema import MainDatasetRow


def _valid_row():
    return MainDatasetRow(
        season=2024,
        round=1,
        driver_code="VER",
        driver_number=1,
        grand_prix="Test GP",
        country="Test",
        circuit="Test Circuit",
        race_start_utc=datetime(2024, 1, 1, tzinfo=UTC),
        race_end_utc=datetime(2024, 1, 2, tzinfo=UTC),
        prediction_timestamp=datetime(2024, 1, 1, tzinfo=UTC),
        session_state="PRE_WEEKEND",
        data_retrieved_at=datetime.now(UTC),
    )


def test_write_read_roundtrip():
    rows = [_valid_row()]

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        path = write_dataset_partition(rows, out_dir, "v1", "v1")
        assert path.exists()

        df, meta = read_dataset_partition(path.parent)
        assert len(df) == 1
        assert df.iloc[0]["driver_code"] == "VER"
        assert meta["n_rows"] == 1
        assert meta["checksum_sha256"] is not None
        assert meta["dataset_version"] == "v1"
        assert meta["feature_version"] == "v1"


def test_write_multiple_rows_same_partition():
    rows = [
        _valid_row(),
        MainDatasetRow(
            season=2024,
            round=1,
            driver_code="NOR",
            driver_number=4,
            grand_prix="Test GP",
            country="Test",
            circuit="Test Circuit",
            race_start_utc=datetime(2024, 1, 1, tzinfo=UTC),
            race_end_utc=datetime(2024, 1, 2, tzinfo=UTC),
            prediction_timestamp=datetime(2024, 1, 1, tzinfo=UTC),
            session_state="PRE_WEEKEND",
            data_retrieved_at=datetime.now(UTC),
        ),
    ]

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        path = write_dataset_partition(rows, out_dir, "v1", "v1")
        df, meta = read_dataset_partition(path.parent)
        assert len(df) == 2
        assert set(df["driver_code"].tolist()) == {"VER", "NOR"}
        assert meta["n_rows"] == 2


def test_write_custom_filename():
    rows = [_valid_row()]

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        path = write_dataset_partition(rows, out_dir, "v1", "v1", filename="custom.parquet")
        assert path.name == "custom.parquet"
        assert path.parent.joinpath("custom.parquet.meta.json").exists()


def test_read_validate_checksum_fails_on_corruption():
    rows = [_valid_row()]

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        path = write_dataset_partition(rows, out_dir, "v1", "v1")

        # Corrompre le fichier metadata (pas le parquet)
        meta_path = path.with_name(path.name + ".meta.json")
        meta = json.loads(meta_path.read_text())
        meta["checksum_sha256"] = "wrong_checksum"
        meta_path.write_text(json.dumps(meta))

        with pytest.raises(ValueError, match="Checksum mismatch"):
            read_dataset_partition(path.parent, validate_checksum=True)


def test_row_to_arrow_dict_lists_not_tuples():
    row = _valid_row()
    d = row_to_arrow_dict(row)
    assert isinstance(d["fastf1_sessions_used"], list)
    assert isinstance(d["openf1_sessions_used"], list)


def test_write_empty_raises():
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        with pytest.raises(ValueError, match="empty row list"):
            write_dataset_partition([], out_dir, "v1", "v1")
