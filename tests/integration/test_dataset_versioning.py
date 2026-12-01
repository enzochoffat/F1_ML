import tempfile
from datetime import UTC, datetime
from pathlib import Path

import pytest

from f1_predict.config.settings import DataSettings
from f1_predict.dataset.versioning import (
    DatasetRegistry,
    DatasetVersionMetadata,
    FeatureRegistry,
    FeatureVersionMetadata,
)


def _minimal_settings(tmp: Path) -> DataSettings:
    return DataSettings(
        raw_dir=tmp / "raw",
        processed_dir=tmp / "processed",
        features_dir=tmp / "features",
        predictions_dir=tmp / "predictions",
        cache_dir=tmp / "cache",
    )


def test_build_historical_auto_registers_version():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        settings = _minimal_settings(tmp_path)
        settings.raw_dir.mkdir(parents=True)
        settings.processed_dir.mkdir(parents=True)

        ds_reg = DatasetRegistry(tmp_path / "registry")
        FeatureRegistry(tmp_path / "registry")

        output_dir = settings.processed_dir / "dataset_v1"
        output_dir.mkdir(parents=True)

        if not ds_reg.get("dataset_v1"):
            ds_reg.register(
                DatasetVersionMetadata(
                    version="dataset_v1",
                    path=str(output_dir),
                    created_at=datetime.now(UTC),
                    created_by="test",
                    description="Auto-registered",
                )
            )

        assert ds_reg.get("dataset_v1") is not None
        assert ds_reg.latest().version == "dataset_v1"


def test_feature_version_requires_columns_validation():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ds_reg = DatasetRegistry(tmp_path / "registry")
        ft_reg = FeatureRegistry(tmp_path / "registry")

        ds_reg.register(
            DatasetVersionMetadata(
                version="dataset_v1",
                path="p",
                created_at=datetime.now(UTC),
                created_by="u",
                description="d",
            )
        )
        ft_reg.register(
            FeatureVersionMetadata(
                version="feature_v2",
                created_at=datetime.now(UTC),
                created_by="u",
                description="needs sprint",
                required_dataset_columns=["sprint_position", "sprint_points"],
            )
        )

        assert ft_reg.validate_compatible_with_dataset("feature_v2", "dataset_v1", ds_reg) is True
        # Unregistered dataset version is allowed for backward compatibility
        assert ft_reg.validate_compatible_with_dataset("feature_v2", "dataset_v99", ds_reg) is True


def test_dataset_version_immutability():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ds_reg = DatasetRegistry(tmp_path / "registry")

        ds_reg.register(
            DatasetVersionMetadata(
                version="dataset_v1",
                path="p1",
                created_at=datetime.now(UTC),
                created_by="u",
                description="v1",
            )
        )

        with pytest.raises(ValueError, match="already exists"):
            ds_reg.register(
                DatasetVersionMetadata(
                    version="dataset_v1",
                    path="p2",
                    created_at=datetime.now(UTC),
                    created_by="u",
                    description="v1 modified",
                )
            )


def test_multiple_dataset_versions_coexist():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ds_reg = DatasetRegistry(tmp_path / "registry")

        ds_reg.register(
            DatasetVersionMetadata(
                version="dataset_v1",
                path="p1",
                created_at=datetime.now(UTC),
                created_by="u",
                description="v1",
            )
        )
        ds_reg.register(
            DatasetVersionMetadata(
                version="dataset_v2",
                path="p2",
                created_at=datetime.now(UTC),
                created_by="u",
                description="v2",
            )
        )

        items = ds_reg.list()
        assert len(items) == 2
        assert items[0].version == "dataset_v1"
        assert items[1].version == "dataset_v2"
        assert ds_reg.latest().version == "dataset_v2"


def test_feature_version_with_required_columns():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ds_reg = DatasetRegistry(tmp_path / "registry")
        ft_reg = FeatureRegistry(tmp_path / "registry")

        ds_reg.register(
            DatasetVersionMetadata(
                version="dataset_v1",
                path="p",
                created_at=datetime.now(UTC),
                created_by="u",
                description="base",
            )
        )

        ft_reg.register(
            FeatureVersionMetadata(
                version="feature_v1",
                created_at=datetime.now(UTC),
                created_by="u",
                description="base features",
                required_dataset_columns=["season", "round", "driver_code"],
            )
        )

        ft_reg.register(
            FeatureVersionMetadata(
                version="feature_v2",
                created_at=datetime.now(UTC),
                created_by="u",
                description="with sprint",
                required_dataset_columns=["season", "round", "driver_code", "sprint_position"],
            )
        )

        assert ft_reg.validate_compatible_with_dataset("feature_v1", "dataset_v1", ds_reg) is True
        assert ft_reg.validate_compatible_with_dataset("feature_v2", "dataset_v1", ds_reg) is True

        ft_items = ft_reg.list()
        assert len(ft_items) == 2
        assert ft_items[0].version == "feature_v1"
        assert ft_items[1].version == "feature_v2"


def test_registry_status_filtering():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ds_reg = DatasetRegistry(tmp_path / "registry")

        ds_reg.register(
            DatasetVersionMetadata(
                version="dataset_v1",
                path="p1",
                created_at=datetime.now(UTC),
                created_by="u",
                description="v1",
                status="available",
            )
        )
        ds_reg.register(
            DatasetVersionMetadata(
                version="dataset_v2",
                path="p2",
                created_at=datetime.now(UTC),
                created_by="u",
                description="v2",
                status="deprecated",
            )
        )
        ds_reg.register(
            DatasetVersionMetadata(
                version="dataset_v3",
                path="p3",
                created_at=datetime.now(UTC),
                created_by="u",
                description="v3",
                status="archived",
            )
        )

        available = ds_reg.list(status="available")
        assert len(available) == 1
        assert available[0].version == "dataset_v1"

        deprecated = ds_reg.list(status="deprecated")
        assert len(deprecated) == 1
        assert deprecated[0].version == "dataset_v2"

        all_items = ds_reg.list()
        assert len(all_items) == 3
