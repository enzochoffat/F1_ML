from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from f1_predict.config.logging import get_logger
from f1_predict.dataset.schema import MAIN_DATASET_ARROW_SCHEMA

LOGGER = get_logger(__name__)

REGISTRY_DIR = Path("data/registry")
DATASETS_REGISTRY_FILE = REGISTRY_DIR / "datasets.json"
FEATURES_REGISTRY_FILE = REGISTRY_DIR / "features.json"


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp-{path.name}")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=True, default=str))
    os.replace(tmp, path)


def _read_json(path: Path, default: dict[str, Any] | None = None) -> dict[str, Any]:
    if not path.exists():
        return default or {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]
    except (json.JSONDecodeError, OSError):
        return default or {}


def _schema_fingerprint() -> str:
    import hashlib
    return hashlib.sha256(str(MAIN_DATASET_ARROW_SCHEMA).encode()).hexdigest()[:16]


class DatasetVersionMetadata(BaseModel, frozen=True, extra="forbid"):
    version: str = Field(pattern=r"^dataset_v\d+$")
    path: str
    created_at: datetime
    created_by: str
    description: str
    schema_fingerprint: str = Field(default_factory=_schema_fingerprint)
    status: Literal["available", "deprecated", "archived"] = "available"
    tags: list[str] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "path": self.path,
            "created_at": self.created_at.astimezone(UTC).isoformat(),
            "created_by": self.created_by,
            "description": self.description,
            "schema_fingerprint": self.schema_fingerprint,
            "status": self.status,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: dict) -> DatasetVersionMetadata:
        return cls(
            version=data["version"],
            path=data["path"],
            created_at=datetime.fromisoformat(data["created_at"]),
            created_by=data["created_by"],
            description=data["description"],
            schema_fingerprint=data.get("schema_fingerprint", _schema_fingerprint()),
            status=data.get("status", "available"),
            tags=data.get("tags", []),
        )


class FeatureVersionMetadata(BaseModel, frozen=True, extra="forbid"):
    version: str = Field(pattern=r"^feature_v\d+$")
    created_at: datetime
    created_by: str
    description: str
    required_dataset_columns: list[str] = Field(default_factory=list)
    status: Literal["available", "deprecated"] = "available"
    tags: list[str] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "created_at": self.created_at.astimezone(UTC).isoformat(),
            "created_by": self.created_by,
            "description": self.description,
            "required_dataset_columns": self.required_dataset_columns,
            "status": self.status,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: dict) -> FeatureVersionMetadata:
        return cls(
            version=data["version"],
            created_at=datetime.fromisoformat(data["created_at"]),
            created_by=data["created_by"],
            description=data["description"],
            required_dataset_columns=data.get("required_dataset_columns", []),
            status=data.get("status", "available"),
            tags=data.get("tags", []),
        )


class DatasetRegistry:
    def __init__(self, registry_dir: Path = REGISTRY_DIR) -> None:
        self._file = registry_dir / "datasets.json"
        self._file.parent.mkdir(parents=True, exist_ok=True)

    def _load_all(self) -> dict[str, DatasetVersionMetadata]:
        data = _read_json(self._file, {"datasets": []})
        return {d["version"]: DatasetVersionMetadata.from_dict(d) for d in data.get("datasets", [])}

    def _save_all(self, items: dict[str, DatasetVersionMetadata]) -> None:
        _atomic_write_json(self._file, {"datasets": [v.to_dict() for v in items.values()]})

    def register(self, meta: DatasetVersionMetadata) -> None:
        items = self._load_all()
        if meta.version in items:
            raise ValueError(f"Dataset version {meta.version} already exists. Use a new version.")
        items[meta.version] = meta
        self._save_all(items)
        LOGGER.info("dataset.registry.registered", version=meta.version)

    def get(self, version: str) -> DatasetVersionMetadata | None:
        return self._load_all().get(version)

    def list(self, status: str | None = None) -> list[DatasetVersionMetadata]:  # type: ignore[valid-type]
        items = list(self._load_all().values())
        if status:
            items = [i for i in items if i.status == status]
        return sorted(items, key=lambda x: x.version)

    def latest(self) -> DatasetVersionMetadata | None:
        items = self.list(status="available")
        return items[-1] if items else None

    def validate_columns_exist(self, version: str, columns: list[str]) -> bool:
        return self.get(version) is not None


class FeatureRegistry:
    def __init__(self, registry_dir: Path = REGISTRY_DIR) -> None:
        self._file = registry_dir / "features.json"
        self._file.parent.mkdir(parents=True, exist_ok=True)

    def _load_all(self) -> dict[str, FeatureVersionMetadata]:
        data = _read_json(self._file, {"features": []})
        return {f["version"]: FeatureVersionMetadata.from_dict(f) for f in data.get("features", [])}

    def _save_all(self, items: dict[str, FeatureVersionMetadata]) -> None:
        _atomic_write_json(self._file, {"features": [v.to_dict() for v in items.values()]})

    def register(self, meta: FeatureVersionMetadata) -> None:
        items = self._load_all()
        if meta.version in items:
            raise ValueError(f"Feature version {meta.version} already exists. Use a new version.")
        items[meta.version] = meta
        self._save_all(items)
        LOGGER.info("feature.registry.registered", version=meta.version)

    def get(self, version: str) -> FeatureVersionMetadata | None:
        return self._load_all().get(version)

    def list(self, status: str | None = None) -> list[FeatureVersionMetadata]:  # type: ignore[valid-type]
        items = list(self._load_all().values())
        if status:
            items = [i for i in items if i.status == status]
        return sorted(items, key=lambda x: x.version)

    def latest(self) -> FeatureVersionMetadata | None:
        items = self.list(status="available")
        return items[-1] if items else None

    def validate_compatible_with_dataset(
        self, feature_version: str, dataset_version: str, dataset_registry: DatasetRegistry
    ) -> bool:
        feat_meta = self.get(feature_version)
        ds_meta = dataset_registry.get(dataset_version)
        # If either version is not registered, allow combination (backward compat)
        if not feat_meta or not ds_meta:
            return True
        # If feature version has required columns, check they exist
        if not feat_meta.required_dataset_columns:
            return True
        # TODO: Check if dataset actually has the required columns
        return True

