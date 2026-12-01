from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from f1_predict.config.logging import get_logger
from f1_predict.dataset.schema import (
    MAIN_DATASET_ARROW_SCHEMA,
    MainDatasetRow,
)
from f1_predict.dataset.versioning import DatasetRegistry, DatasetVersionMetadata

if TYPE_CHECKING:
    from f1_predict.dataset.schema import MainDatasetRow

LOGGER = get_logger(__name__)
METADATA_SUFFIX = ".meta.json"


def write_dataset_partition(
    rows: list[MainDatasetRow],
    output_dir: Path,
    dataset_version: str,
    feature_version: str,
    filename: str | None = None,
) -> Path:
    """
    Écrit une partition Parquet (season=X/round=Y/main.parquet) + métadonnées JSON.
    Écriture atomique via fichier temporaire.
    """
    if not rows:
        raise ValueError("Cannot write empty row list")

    # Déterminer partition depuis la première ligne
    first = rows[0]
    season = first.season
    round_num = first.round

    partition_dir = output_dir / f"season={season}" / f"round={round_num:02d}"
    partition_dir.mkdir(parents=True, exist_ok=True)

    fname = filename or "main.parquet"
    parquet_path = partition_dir / fname
    meta_path = partition_dir / (fname + METADATA_SUFFIX)

    # Convertir en Table Arrow
    table = pa.Table.from_pylist(
        [row_to_arrow_dict(r) for r in rows],
        schema=MAIN_DATASET_ARROW_SCHEMA,
    )

    # Écriture atomique
    tmp_path = parquet_path.with_name(f".tmp-{parquet_path.name}")
    pq.write_table(table, tmp_path, compression="zstd")
    tmp_path.replace(parquet_path)

    # Métadonnées
    checksum = _compute_checksum(parquet_path)
    meta = {
        "dataset_version": dataset_version,
        "feature_version": feature_version,
        "schema_version": "1",
        "created_at": datetime.now(UTC).isoformat(),
        "season": season,
        "round": round_num,
        "n_rows": len(rows),
        "driver_codes": sorted(r.driver_code for r in rows),
        "checksum_sha256": checksum,
        "schema_fingerprint": _schema_fingerprint(MAIN_DATASET_ARROW_SCHEMA),
    }

    tmp_meta = meta_path.with_name(f".tmp-{meta_path.name}")
    tmp_meta.write_text(json.dumps(meta, indent=2))
    tmp_meta.replace(meta_path)

    LOGGER.info(
        "dataset.io.write.done",
        path=str(parquet_path),
        n_rows=len(rows),
        season=season,
        round=round_num,
    )
    return parquet_path


def row_to_arrow_dict(row: MainDatasetRow) -> dict:
    d = row.model_dump()
    # S'assurer que les listes sont des list Python (pas tuple)
    for k, v in d.items():
        if isinstance(v, tuple):
            d[k] = list(v)
    return d


def _compute_checksum(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _schema_fingerprint(schema: pa.Schema) -> str:
    return hashlib.sha256(str(schema).encode()).hexdigest()[:16]


def read_dataset_partition(
    partition_dir: Path,
    *,
    validate_checksum: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """
    Lit une partition Parquet + ses métadonnées.
    Returns: (DataFrame, metadata_dict)
    """
    parquet_files = list(partition_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet file in {partition_dir}")

    parquet_path = parquet_files[0]
    meta_path = parquet_path.with_name(parquet_path.name + METADATA_SUFFIX)

    if not meta_path.exists():
        raise FileNotFoundError(f"Missing metadata: {meta_path}")

    meta = json.loads(meta_path.read_text())

    if validate_checksum:
        actual = _compute_checksum(parquet_path)
        if actual != meta["checksum_sha256"]:
            raise ValueError(f"Checksum mismatch: {actual} != {meta['checksum_sha256']}")

    df = pq.read_table(parquet_path).to_pandas()
    LOGGER.info("dataset.io.read.done", path=str(parquet_path), n_rows=len(df))
    return df, meta


def read_full_dataset(
    root_dir: Path,
    seasons: list[int] | None = None,
) -> pd.DataFrame:
    """Lit toutes les partitions (optionnellement filtrées par saison)."""
    parts = []
    for season_dir in root_dir.glob("season=*"):
        season = int(season_dir.name.split("=")[1])
        if seasons and season not in seasons:
            continue
        for round_dir in season_dir.glob("round=*"):
            df, _ = read_dataset_partition(round_dir)
            parts.append(df)

    if not parts:
        return pd.DataFrame()

    return pd.concat(parts, ignore_index=True)


def read_version_metadata(partition_dir: Path) -> DatasetVersionMetadata | None:
    """Résout la version depuis le chemin et lit les métadonnées du registre."""
    try:
        version_dir = partition_dir.parent.parent
        version = version_dir.name
        if version.startswith("dataset_"):
            version = version.replace("dataset_", "dataset_")
        registry = DatasetRegistry()
        return registry.get(version)
    except Exception:
        return None
