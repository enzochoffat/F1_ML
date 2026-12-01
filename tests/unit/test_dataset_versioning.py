import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import pytest

from f1_predict.dataset.versioning import (
    DatasetRegistry,
    DatasetVersionMetadata,
    FeatureRegistry,
    FeatureVersionMetadata,
)


def _valid_dataset_meta():
    return DatasetVersionMetadata(
        version="dataset_v1",
        path="data/processed/dataset_v1",
        created_at=datetime.now(UTC),
        created_by="test",
        description="Test dataset",
    )


def _valid_feature_meta():
    return FeatureVersionMetadata(
        version="feature_v1",
        created_at=datetime.now(UTC),
        created_by="test",
        description="Test features",
        required_dataset_columns=["season", "round", "driver_code"],
    )


def test_dataset_registry_register_and_get():
    with tempfile.TemporaryDirectory() as tmp:
        reg = DatasetRegistry(Path(tmp) / "registry")
        meta = _valid_dataset_meta()
        reg.register(meta)
        got = reg.get("dataset_v1")
        assert got is not None
        assert got.version == "dataset_v1"
        assert got.description == "Test dataset"


def test_dataset_registry_duplicate_raises():
    with tempfile.TemporaryDirectory() as tmp:
        reg = DatasetRegistry(Path(tmp) / "registry")
        meta = _valid_dataset_meta()
        reg.register(meta)
        with pytest.raises(ValueError, match="already exists"):
            reg.register(meta)


def test_dataset_registry_list():
    with tempfile.TemporaryDirectory() as tmp:
        reg = DatasetRegistry(Path(tmp) / "registry")
        reg.register(_valid_dataset_meta())
        reg.register(
            DatasetVersionMetadata(
                version="dataset_v2",
                path="p",
                created_at=datetime.now(UTC),
                created_by="u",
                description="d2",
            )
        )
        items = reg.list()
        assert len(items) == 2
        assert items[0].version == "dataset_v1"
        assert items[1].version == "dataset_v2"


def test_dataset_registry_list_with_status():
    with tempfile.TemporaryDirectory() as tmp:
        reg = DatasetRegistry(Path(tmp) / "registry")
        reg.register(_valid_dataset_meta())
        meta2 = DatasetVersionMetadata(
            version="dataset_v2",
            path="p",
            created_at=datetime.now(UTC),
            created_by="u",
            description="d2",
            status="deprecated",
        )
        reg.register(meta2)
        items = reg.list(status="available")
        assert len(items) == 1
        assert items[0].version == "dataset_v1"
        items_all = reg.list()
        assert len(items_all) == 2


def test_dataset_registry_latest():
    with tempfile.TemporaryDirectory() as tmp:
        reg = DatasetRegistry(Path(tmp) / "registry")
        assert reg.latest() is None
        reg.register(_valid_dataset_meta())
        latest = reg.latest()
        assert latest.version == "dataset_v1"


def test_feature_registry_register_and_get():
    with tempfile.TemporaryDirectory() as tmp:
        reg = FeatureRegistry(Path(tmp) / "registry")
        meta = _valid_feature_meta()
        reg.register(meta)
        got = reg.get("feature_v1")
        assert got is not None
        assert got.required_dataset_columns == ["season", "round", "driver_code"]


def test_feature_registry_duplicate_raises():
    with tempfile.TemporaryDirectory() as tmp:
        reg = FeatureRegistry(Path(tmp) / "registry")
        meta = _valid_feature_meta()
        reg.register(meta)
        with pytest.raises(ValueError, match="already exists"):
            reg.register(meta)


def test_feature_registry_validate_compatible():
    with tempfile.TemporaryDirectory() as tmp:
        ds_reg = DatasetRegistry(Path(tmp) / "registry")
        ft_reg = FeatureRegistry(Path(tmp) / "registry")
        ds_reg.register(_valid_dataset_meta())
        ft_reg.register(_valid_feature_meta())
        assert ft_reg.validate_compatible_with_dataset("feature_v1", "dataset_v1", ds_reg) is True
        # Unregistered versions are allowed for backward compatibility
        assert ft_reg.validate_compatible_with_dataset("feature_v1", "dataset_v99", ds_reg) is True
        assert ft_reg.validate_compatible_with_dataset("feature_v99", "dataset_v1", ds_reg) is True


def test_atomic_write_creates_valid_json():
    with tempfile.TemporaryDirectory() as tmp:
        reg = DatasetRegistry(Path(tmp) / "registry")
        reg.register(_valid_dataset_meta())
        registry_file = Path(tmp) / "registry" / "datasets.json"
        assert registry_file.exists()
        content = json.loads(registry_file.read_text())
        assert "datasets" in content
        assert len(content["datasets"]) == 1
        assert content["datasets"][0]["version"] == "dataset_v1"


def test_feature_registry_list_and_latest():
    with tempfile.TemporaryDirectory() as tmp:
        reg = FeatureRegistry(Path(tmp) / "registry")
        reg.register(_valid_feature_meta())
        reg.register(
            FeatureVersionMetadata(
                version="feature_v2", created_at=datetime.now(UTC), created_by="u", description="f2"
            )
        )
        items = reg.list()
        assert len(items) == 2
        latest = reg.latest()
        assert latest.version == "feature_v2"


def test_dataset_version_metadata_to_dict():
    meta = _valid_dataset_meta()
    d = meta.to_dict()
    assert d["version"] == "dataset_v1"
    assert d["description"] == "Test dataset"
    assert "created_at" in d
    assert "schema_fingerprint" in d


def test_feature_version_metadata_to_dict():
    meta = _valid_feature_meta()
    d = meta.to_dict()
    assert d["version"] == "feature_v1"
    assert d["required_dataset_columns"] == ["season", "round", "driver_code"]


def test_registry_persists_across_instances():
    with tempfile.TemporaryDirectory() as tmp:
        reg1 = DatasetRegistry(Path(tmp) / "registry")
        reg1.register(_valid_dataset_meta())

        reg2 = DatasetRegistry(Path(tmp) / "registry")
        got = reg2.get("dataset_v1")
        assert got is not None
        assert got.version == "dataset_v1"
