"""DATA-006 — Raw Data Repository unifié (JSON + Parquet).

Stockage brut pour toutes les sources : openf1, fastf1, weather.
Structure: data/raw/{season}/{race_id}/{source}/{endpoint}__{session_name}
__{fingerprint}.{json|parquet}
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Generic, Literal, Protocol, TypeVar

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from structlog.stdlib import BoundLogger

from f1_predict.config.logging import get_logger
from f1_predict.data.openf1_schemas import DataAvailability
from f1_predict.domain.race import RaceContext

__all__ = [
    "RawDataRepository",
    "JsonRawDataRepository",
    "RawDataMetadata",
    "RawDataDoc",
    "RAW_SCHEMA_VERSION",
    "METADATA_SUFFIX",
    "PAYLOAD_JSON_SUFFIX",
    "PAYLOAD_PARQUET_SUFFIX",
]

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------
RAW_SCHEMA_VERSION = 2
METADATA_SUFFIX = ".meta.json"
PAYLOAD_JSON_SUFFIX = ".json"
PAYLOAD_PARQUET_SUFFIX = ".parquet"

VALID_SOURCES = ("openf1", "fastf1", "weather")
VALID_FORMATS = ("json", "parquet", "auto")

T = TypeVar("T")


# ---------------------------------------------------------------------------
# Métadonnées & Document (DATA-008 provenance)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RawDataMetadata:
    """Métadonnées complètes d'un artefact brut (provenance DATA-008)."""

    schema_version: int = RAW_SCHEMA_VERSION
    source: str = ""  # "openf1" | "fastf1" | "weather"
    endpoint: str = ""  # "laps", "telemetry", "sessions", ...
    params: dict[str, str] = field(default_factory=dict)
    fingerprint: str = ""  # SHA1 canonique des params
    season: int = 0
    race_id: str = ""  # "2026-18"
    event_key: str = ""  # "2026-singapore-grand-prix"
    session_name: str | None = None  # Nom canonique: "FP1", "Qualifying", "Race"
    session_key: int | str | None = None  # Clé technique API si dispo
    retrieved_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    availability: DataAvailability = DataAvailability.UNAVAILABLE
    n_records: int = 0
    duration_ms: float | None = None
    checksum: str = ""  # SHA256 du payload
    format: Literal["json", "parquet"] = "json"
    columns: tuple[str, ...] | None = None  # Colonnes si Parquet

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source": self.source,
            "endpoint": self.endpoint,
            "params": self.params,
            "fingerprint": self.fingerprint,
            "season": self.season,
            "race_id": self.race_id,
            "event_key": self.event_key,
            "session_name": self.session_name,
            "session_key": self.session_key,
            "retrieved_at": self.retrieved_at.astimezone(UTC).isoformat(),
            "availability": str(self.availability),
            "n_records": self.n_records,
            "duration_ms": self.duration_ms,
            "checksum": self.checksum,
            "format": self.format,
            "columns": list(self.columns) if self.columns else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RawDataMetadata:
        return cls(
            schema_version=data.get("schema_version", RAW_SCHEMA_VERSION),
            source=data["source"],
            endpoint=data["endpoint"],
            params=data["params"],
            fingerprint=data["fingerprint"],
            season=data["season"],
            race_id=data["race_id"],
            event_key=data["event_key"],
            session_name=data.get("session_name"),
            session_key=data.get("session_key"),
            retrieved_at=datetime.fromisoformat(data["retrieved_at"]),
            availability=DataAvailability(data["availability"]),
            n_records=data["n_records"],
            duration_ms=data.get("duration_ms"),
            checksum=data["checksum"],
            format=data.get("format", "json"),
            columns=tuple(data["columns"]) if data.get("columns") else None,
        )


@dataclass(frozen=True)
class RawDataDoc(Generic[T]):
    """Document complet : chemin + métadonnées + payload."""

    path: Path
    meta: RawDataMetadata
    payload: T


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def compute_fingerprint(params: dict[str, str]) -> str:
    """Empreinte stable et indépendante de l'ordre des paramètres."""
    canonical = json.dumps(sorted(params.items()), separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:12]


def compute_checksum(data: bytes) -> str:
    """SHA256 hex digest."""
    return hashlib.sha256(data).hexdigest()


def _atomic_write(path: Path, content: bytes) -> None:
    tmp = path.with_name(f".tmp-{path.name}")
    tmp.write_bytes(content)
    os.replace(tmp, path)


def _session_dir_name(session_name: str | None) -> str:
    """Nom de dossier sûr pour session (canonique ou 'unknown')."""
    if session_name is None:
        return "unknown"
    return session_name.strip().replace(" ", "_").replace("/", "_")


# ---------------------------------------------------------------------------
# Protocol unifié
# ---------------------------------------------------------------------------
class RawDataRepository(Protocol):
    """Contrat de stockage brut unifié pour toutes les sources."""

    def save(
        self,
        source: Literal["openf1", "fastf1", "weather"],
        endpoint: str,
        params: dict[str, str],
        payload: list[dict[str, Any]] | pd.DataFrame,
        *,
        race_context: RaceContext,
        session_name: str | None = None,
        availability: DataAvailability,
        duration_ms: float | None = None,
        format: Literal["json", "parquet", "auto"] = "auto",
    ) -> Path: ...

    def load(
        self,
        source: str,
        endpoint: str,
        params: dict[str, str],
        *,
        race_context: RaceContext,
        session_name: str | None = None,
    ) -> RawDataDoc[list[dict[str, Any]]] | None: ...

    def load_parquet(
        self,
        source: str,
        endpoint: str,
        params: dict[str, str],
        *,
        race_context: RaceContext,
        session_name: str | None = None,
    ) -> pd.DataFrame | None: ...

    def list_available(
        self,
        *,
        race_context: RaceContext,
        source: str | None = None,
        endpoint: str | None = None,
    ) -> list[RawDataMetadata]: ...

    def delete_expired(self, max_age_hours: float) -> int: ...


# ---------------------------------------------------------------------------
# Implémentation JSON + Parquet
# ---------------------------------------------------------------------------
class JsonRawDataRepository:
    """Implémentation disque : JSON pour métadonnées/petits payloads, Parquet pour gros volumes."""

    def __init__(
        self,
        root: Path,
        *,
        cache_max_age_hours: float | None = None,
        parquet_compression: Literal["zstd", "snappy", "gzip", "none"] = "zstd",
        clock: Callable[[], datetime] | None = None,
        logger: BoundLogger | None = None,
    ) -> None:
        self._root = Path(root)
        self._cache_max_age_hours = cache_max_age_hours
        self._parquet_compression = "zstd" if parquet_compression == "zstd" else parquet_compression
        self._clock = clock if clock is not None else (lambda: datetime.now(UTC))
        self._logger = logger if logger is not None else get_logger(__name__)

    # ------------------------------------------------------------------
    # Résolution chemins
    # ------------------------------------------------------------------
    def _base_dir(self, race_context: RaceContext, source: str) -> Path:
        return self._root / str(race_context.season) / race_context.race_id / source

    def _payload_path(
        self,
        race_context: RaceContext,
        source: str,
        endpoint: str,
        session_name: str | None,
        fingerprint: str,
        format: Literal["json", "parquet"],
    ) -> Path:
        base = self._base_dir(race_context, source)
        session_part = _session_dir_name(session_name)
        stem = f"{endpoint}__{session_part}__{fingerprint}"
        suffix = PAYLOAD_PARQUET_SUFFIX if format == "parquet" else PAYLOAD_JSON_SUFFIX
        return base / f"{stem}{suffix}"

    def _meta_path(self, payload_path: Path) -> Path:
        return payload_path.with_name(payload_path.stem + METADATA_SUFFIX)

    # ------------------------------------------------------------------
    # Écriture
    # ------------------------------------------------------------------
    def save(
        self,
        source: Literal["openf1", "fastf1", "weather"],
        endpoint: str,
        params: dict[str, str],
        payload: list[dict[str, Any]] | pd.DataFrame,
        *,
        race_context: RaceContext,
        session_name: str | None = None,
        availability: DataAvailability,
        duration_ms: float | None = None,
        format: Literal["json", "parquet", "auto"] = "auto",
    ) -> Path:
        if source not in VALID_SOURCES:
            raise ValueError(f"Invalid source: {source}. Must be one of {VALID_SOURCES}")

        # Détermination format
        if format == "auto":
            # Parquet pour telemetry et gros volumes (heuristique: > 1000 lignes
            # ou endpoint telemetry)
            is_dataframe = hasattr(payload, "to_parquet")  # pd.DataFrame
            is_large = is_dataframe or (isinstance(payload, list) and len(payload) > 1000)
            is_telemetry = endpoint in ("telemetry", "laps", "position", "intervals")
            format = "parquet" if (is_dataframe or (is_large and is_telemetry)) else "json"

        # Serialization
        retrieved_at = self._clock()
        fingerprint = compute_fingerprint(params)

        if format == "parquet":
            payload_bytes, n_records, columns = self._serialize_parquet(payload)
        else:
            payload_bytes = self._serialize_json(payload)
            n_records = len(payload) if isinstance(payload, list) else 0
            columns = None

        checksum = compute_checksum(payload_bytes)

        # Métadonnées
        meta = RawDataMetadata(
            source=source,
            endpoint=endpoint,
            params=dict(params),
            fingerprint=fingerprint,
            season=race_context.season,
            race_id=race_context.race_id,
            event_key=race_context.event_key,
            session_name=session_name,
            session_key=params.get("session_key") if "session_key" in params else None,
            retrieved_at=retrieved_at,
            availability=availability,
            n_records=n_records,
            duration_ms=duration_ms,
            checksum=checksum,
            format=format,
            columns=columns,
        )

        # Écriture atomique
        payload_path = self._payload_path(
            race_context, source, endpoint, session_name, fingerprint, format
        )
        meta_path = self._meta_path(payload_path)
        payload_path.parent.mkdir(parents=True, exist_ok=True)

        _atomic_write(payload_path, payload_bytes)
        meta_json = json.dumps(meta.to_dict(), indent=2, ensure_ascii=True)
        _atomic_write(meta_path, meta_json.encode("utf-8"))

        self._logger.debug(
            "raw_store.saved",
            source=source,
            endpoint=endpoint,
            race_id=race_context.race_id,
            session_name=session_name,
            format=format,
            n_records=n_records,
            path=str(payload_path),
        )
        return payload_path

    def _serialize_json(self, payload: list[dict[str, Any]]) -> bytes:
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=True, default=str).encode(
            "utf-8"
        )

    def _serialize_parquet(
        self, payload: list[dict[str, Any]] | pd.DataFrame
    ) -> tuple[bytes, int, tuple[str, ...]]:
        import pandas as pd

        df = payload if isinstance(payload, pd.DataFrame) else pd.DataFrame(payload)
        n_records = len(df)
        columns = tuple(df.columns)
        table = pa.Table.from_pandas(df)
        sink = pa.BufferOutputStream()
        pq.write_table(table, sink, compression=self._parquet_compression)
        return sink.getvalue().to_pybytes(), n_records, columns

    # ------------------------------------------------------------------
    # Lecture JSON
    # ------------------------------------------------------------------
    def load(
        self,
        source: str,
        endpoint: str,
        params: dict[str, str],
        *,
        race_context: RaceContext,
        session_name: str | None = None,
    ) -> RawDataDoc[list[dict[str, Any]]] | None:
        fingerprint = compute_fingerprint(params)
        candidate = self._find_candidate(
            race_context, source, endpoint, session_name, fingerprint, "json"
        )
        if candidate is None:
            return None

        meta = self._read_meta(candidate)
        if meta is None:
            return None

        if not self._validate_meta(meta, source, endpoint, fingerprint, session_name):
            return None

        if self._is_expired(meta):
            return None

        try:
            payload_bytes = candidate.read_bytes()
            if meta.checksum and compute_checksum(payload_bytes) != meta.checksum:
                self._logger.warning("raw_store.checksum_mismatch", path=str(candidate))
                return None
            payload = json.loads(payload_bytes.decode("utf-8"))
        except (OSError, ValueError, TypeError) as exc:
            self._logger.warning("raw_store.read_failed", path=str(candidate), error=str(exc))
            return None

        return RawDataDoc(path=candidate, meta=meta, payload=payload)

    # ------------------------------------------------------------------
    # Lecture Parquet
    # ------------------------------------------------------------------
    def load_parquet(
        self,
        source: str,
        endpoint: str,
        params: dict[str, str],
        *,
        race_context: RaceContext,
        session_name: str | None = None,
    ) -> pd.DataFrame | None:
        fingerprint = compute_fingerprint(params)
        candidate = self._find_candidate(
            race_context, source, endpoint, session_name, fingerprint, "parquet"
        )
        if candidate is None:
            return None

        meta = self._read_meta(candidate)
        if meta is None or meta.format != "parquet":
            return None

        if not self._validate_meta(meta, source, endpoint, fingerprint, session_name):
            return None

        if self._is_expired(meta):
            return None

        try:
            import pandas as pd

            df = pd.read_parquet(candidate)
            if meta.checksum:
                payload_bytes = candidate.read_bytes()
                if compute_checksum(payload_bytes) != meta.checksum:
                    self._logger.warning("raw_store.checksum_mismatch", path=str(candidate))
                    return None
            return df
        except Exception as exc:
            self._logger.warning(
                "raw_store.parquet_read_failed", path=str(candidate), error=str(exc)
            )
            return None

    # ------------------------------------------------------------------
    # Listing
    # ------------------------------------------------------------------
    def list_available(
        self,
        *,
        race_context: RaceContext,
        source: str | None = None,
        endpoint: str | None = None,
    ) -> list[RawDataMetadata]:
        results: list[RawDataMetadata] = []
        base = self._root / str(race_context.season) / race_context.race_id

        if not base.exists():
            return results

        sources = [source] if source else VALID_SOURCES
        for src in sources:
            src_dir = base / src
            if not src_dir.exists():
                continue
            for meta_file in src_dir.rglob(f"*{METADATA_SUFFIX}"):
                try:
                    # Convert meta file path to payload path (try both .json and .parquet)
                    payload_path = meta_file.with_name(
                        meta_file.stem.replace(METADATA_SUFFIX, PAYLOAD_JSON_SUFFIX)
                    )
                    if not payload_path.exists():
                        payload_path = meta_file.with_name(
                            meta_file.stem.replace(METADATA_SUFFIX, PAYLOAD_PARQUET_SUFFIX)
                        )
                    meta = self._read_meta(payload_path)
                    if meta is None:
                        continue
                    if endpoint and meta.endpoint != endpoint:
                        continue
                    if source and meta.source != source:
                        continue
                    results.append(meta)
                except Exception:
                    continue
        return sorted(results, key=lambda m: (m.source, m.endpoint, m.session_name or ""))

    # ------------------------------------------------------------------
    # Nettoyage
    # ------------------------------------------------------------------
    def delete_expired(self, max_age_hours: float) -> int:
        deleted = 0
        for meta_file in self._root.rglob(f"*{METADATA_SUFFIX}"):
            try:
                # Convert meta file path to payload path (try both .json and .parquet)
                payload_path = meta_file.with_name(
                    meta_file.stem.replace(METADATA_SUFFIX, PAYLOAD_JSON_SUFFIX)
                )
                if not payload_path.exists():
                    payload_path = meta_file.with_name(
                        meta_file.stem.replace(METADATA_SUFFIX, PAYLOAD_PARQUET_SUFFIX)
                    )
                meta = self._read_meta(payload_path)
                if meta is None:
                    continue
                age_hours = (self._clock() - meta.retrieved_at).total_seconds() / 3600.0
                if age_hours > max_age_hours:
                    json_suffix = meta_file.stem.replace(METADATA_SUFFIX, PAYLOAD_JSON_SUFFIX)
                    parquet_suffix = meta_file.stem.replace(METADATA_SUFFIX, PAYLOAD_PARQUET_SUFFIX)
                    payload_candidates = [
                        meta_file.with_name(json_suffix),
                        meta_file.with_name(parquet_suffix),
                    ]
                    for p in payload_candidates:
                        if p.exists():
                            p.unlink()
                    meta_file.unlink()
                    deleted += 1
            except Exception:
                continue
        if deleted:
            self._logger.info(
                "raw_store.expired_deleted", count=deleted, max_age_hours=max_age_hours
            )
        return deleted

    # ------------------------------------------------------------------
    # Helpers internes
    # ------------------------------------------------------------------
    def _find_candidate(
        self,
        race_context: RaceContext,
        source: str,
        endpoint: str,
        session_name: str | None,
        fingerprint: str,
        format: Literal["json", "parquet"],
    ) -> Path | None:
        base = self._base_dir(race_context, source)
        session_part = _session_dir_name(session_name)
        stem = f"{endpoint}__{session_part}__{fingerprint}"
        suffix = PAYLOAD_PARQUET_SUFFIX if format == "parquet" else PAYLOAD_JSON_SUFFIX
        target = base / f"{stem}{suffix}"
        return target if target.exists() else None

    def _read_meta(self, payload_path: Path) -> RawDataMetadata | None:
        meta_path = self._meta_path(payload_path)
        if not meta_path.exists():
            return None
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            return RawDataMetadata.from_dict(data)
        except (OSError, ValueError, TypeError, KeyError):
            return None

    def _validate_meta(
        self,
        meta: RawDataMetadata,
        source: str,
        endpoint: str,
        fingerprint: str,
        session_name: str | None,
    ) -> bool:
        if meta.source != source:
            return False
        if meta.endpoint != endpoint:
            return False
        if meta.fingerprint != fingerprint:
            return False
        return _session_dir_name(meta.session_name) == _session_dir_name(session_name)

    def _is_expired(self, meta: RawDataMetadata) -> bool:
        if self._cache_max_age_hours is None:
            return False
        age_hours = (self._clock() - meta.retrieved_at).total_seconds() / 3600.0
        return age_hours > self._cache_max_age_hours
