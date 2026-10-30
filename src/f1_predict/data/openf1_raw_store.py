"""DATA-004 — Stockage brut minimal des réponses OpenF1 (prototype DATA-006).

Chaque réponse obtenue avec succès peut être persistée en JSON avec un
fichier de métadonnées associé, pour garantir la traçabilité : la source,
l'endpoint, les paramètres, la date de récupération, la session concernée,
le nombre d'enregistrements et le statut de l'opération.

C'est la version MVP : quand le « raw data repository » complet (DATA-006)
sera développé, il devra s'appuyer sur ce même contrat ``OpenF1RawStore``.

Arborescence (legacy) :
    {root}/{year}/{meeting}/{endpoint}__{session_key}__{hash}.json
    {root}/{year}/{meeting}/{endpoint}__{session_key}__{hash}.meta.json

Nouvelle arborescence (DATA-006) :
    data/raw/{season}/{race_id}/openf1/{endpoint}__{session_name}__{fingerprint}.json
    data/raw/{season}/{race_id}/openf1/{endpoint}__{session_name}__{fingerprint}.meta.json
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from structlog.stdlib import BoundLogger

from f1_predict.config.logging import get_logger
from f1_predict.data.openf1_schemas import (
    DataAvailability,
    OpenF1StoreError,
)

__all__ = [
    "JSON_META_SUFFIX",
    "JSON_PAYLOAD_SUFFIX",
    "JsonOpenF1RawStore",
    "OpenF1RawStore",
    "RawDoc",
    "raw_params_fingerprint",
]

JSON_PAYLOAD_SUFFIX = ".json"
JSON_META_SUFFIX = ".meta.json"
_SCHEMA_VERSION = 1

_META_MINIMUM_KEYS: tuple[str, ...] = (
    "source",
    "endpoint",
    "params",
    "retrieved_at",
    "availability",
    "n_records",
)


def raw_params_fingerprint(params: dict[str, str]) -> str:
    """Empreinte stable et indépendante de l'ordre des paramètres."""
    canonical = json.dumps(sorted(params.items()), separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class RawDoc:
    """Un document stocké : payload brut + métadonnées + chemin physique."""

    path: Path
    meta: dict[str, Any]
    payload: list[dict[str, Any]]


class OpenF1RawStore(Protocol):
    """Contrat de stockage brut : immerger une réponse et la retrouver."""

    def save(
        self,
        endpoint: str,
        params: dict[str, str],
        payload: list[dict[str, Any]],
        *,
        year: int | None = None,
        meeting_key: int | None = None,
        session_key: int | str | None = None,
        retrieved_at: datetime,
        availability: DataAvailability,
        duration_ms: float | None = None,
    ) -> Path | None: ...

    def load(
        self,
        endpoint: str,
        params: dict[str, str],
        *,
        session_key: int | str | None = None,
    ) -> RawDoc | None: ...


class JsonOpenF1RawStore:
    """Implémentation JSON (payload + méta) avec structure legacy pour compatibilité."""

    def __init__(
        self,
        root: Path,
        *,
        cache_max_age_hours: float | None = None,
        clock: Callable[[], datetime] | None = None,
        logger: BoundLogger | None = None,
    ) -> None:
        self._root = Path(root)
        self._cache_max_age_hours = cache_max_age_hours
        self._clock = clock if clock is not None else (lambda: datetime.now(UTC))
        self._logger = logger if logger is not None else get_logger(__name__)

    # ------------------------------------------------------------------
    # Écriture (structure legacy pour compatibilité)
    # ------------------------------------------------------------------
    def save(
        self,
        endpoint: str,
        params: dict[str, str],
        payload: list[dict[str, Any]],
        *,
        year: int | None = None,
        meeting_key: int | None = None,
        session_key: int | str | None = None,
        retrieved_at: datetime,
        availability: DataAvailability,
        duration_ms: float | None = None,
    ) -> Path | None:
        """Écriture atomique payload + méta ; renvoie None si l'environnement échoue."""
        try:
            target_dir = (
                self._root
                / str(year if year is not None else "unknown")
                / str(meeting_key if meeting_key is not None else "unknown")
            )
            fingerprint = raw_params_fingerprint(params)
            stem = f"{endpoint}__{session_key if session_key is not None else 'x'}__{fingerprint}"
            meta = self._build_meta(
                endpoint=endpoint,
                params=params,
                year=year,
                meeting_key=meeting_key,
                session_key=session_key,
                retrieved_at=retrieved_at,
                availability=availability,
                duration_ms=duration_ms,
                n_records=len(payload),
                fingerprint=fingerprint,
            )
            payload_bytes = _serialize(payload)
            meta_bytes = _serialize(meta, pretty=True)
            target_dir.mkdir(parents=True, exist_ok=True)
            payload_path = target_dir / f"{stem}{JSON_PAYLOAD_SUFFIX}"
            _atomic_write(payload_path, payload_bytes)
            _atomic_write(target_dir / f"{stem}{JSON_META_SUFFIX}", meta_bytes)
        except (TypeError, ValueError) as exc:
            raise OpenF1StoreError(f"OpenF1 raw store cannot serialize: {exc}") from exc
        except OSError as exc:
            self._logger.warning(
                "openf1.store.failed", endpoint=endpoint, path=str(target_dir), error=str(exc)
            )
            return None
        self._logger.debug(
            "openf1.store.saved",
            endpoint=endpoint,
            path=str(payload_path),
            n_records=len(payload),
            availability=str(availability),
        )
        return payload_path

    @staticmethod
    def _build_meta(
        *,
        endpoint: str,
        params: dict[str, str],
        year: int | None,
        meeting_key: int | None,
        session_key: int | str | None,
        retrieved_at: datetime,
        availability: DataAvailability,
        duration_ms: float | None,
        n_records: int,
        fingerprint: str,
    ) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "schema_version": _SCHEMA_VERSION,
            "source": "openf1",
            "endpoint": endpoint,
            "params": dict(params),
            "fingerprint": fingerprint,
            "year": year,
            "meeting_key": meeting_key,
            "session_key": session_key,
            "retrieved_at": retrieved_at.astimezone(UTC).isoformat(),
            "availability": str(availability),
            "n_records": n_records,
        }
        if duration_ms is not None:
            meta["duration_ms"] = round(duration_ms, 3)
        return meta

    # ------------------------------------------------------------------
    # Lecture (cache local T08)
    # ------------------------------------------------------------------
    def load(
        self,
        endpoint: str,
        params: dict[str, str],
        *,
        session_key: int | str | None = None,
    ) -> RawDoc | None:
        """Retourne la réponse déjà stockée si elle existe et n'a pas expiré."""
        fingerprint = raw_params_fingerprint(params)
        session_part = str(session_key) if session_key is not None else "x"
        candidate = self._find_candidate(endpoint, session_part, fingerprint)
        if candidate is None:
            return None
        try:
            meta = _read_json(candidate.with_name(candidate.stem + JSON_META_SUFFIX))
            payload = _read_json(candidate)
            doc = RawDoc(path=candidate, meta=meta, payload=payload)
        except (OSError, ValueError, TypeError) as exc:
            self._logger.warning("openf1.store.read_failed", path=str(candidate), error=str(exc))
            return None

        invalid = self._validate_meta(doc.meta, endpoint, fingerprint, session_part)
        if invalid:
            self._logger.warning("openf1.store.meta_invalid", path=str(candidate), reason=invalid)
            return None
        if self._is_expired(doc.meta):
            self._logger.debug("openf1.store.cache_expired", path=str(candidate))
            return None
        self._logger.debug("openf1.store.cache_hit", path=str(candidate))
        return doc

    # ------------------------------------------------------------------
    # Helpers internes
    # ------------------------------------------------------------------
    def _find_candidate(self, endpoint: str, session_part: str, fingerprint: str) -> Path | None:
        """Cherche le fichier dans {root}/*/*/{stem}.json (year/meeting incertains)."""
        stem = f"{endpoint}__{session_part}__{fingerprint}"
        matches = sorted(self._root.glob(f"*/*/{stem}{JSON_PAYLOAD_SUFFIX}"))
        if not matches:
            return None
        if len(matches) > 1:
            self._logger.warning("openf1.store.duplicate", endpoint=endpoint, matches=len(matches))
        return matches[0]

    def _validate_meta(
        self,
        meta: dict[str, Any],
        endpoint: str,
        fingerprint: str,
        session_part: str,
    ) -> str | None:
        missing = [k for k in _META_MINIMUM_KEYS if k not in meta]
        if meta.get("schema_version") != _SCHEMA_VERSION:
            return "schema_version"
        if missing:
            return f"missing_meta_keys:{','.join(missing)}"
        if meta.get("source") != "openf1":
            return "source"
        if meta.get("endpoint") != endpoint:
            return "endpoint"
        if meta.get("fingerprint") != fingerprint:
            return "fingerprint"
        if str(meta.get("session_key", "x")) != session_part:
            return "session_key"
        return None

    def _is_expired(self, meta: dict[str, Any]) -> bool:
        if self._cache_max_age_hours is None:
            return False
        try:
            retrieved_at = datetime.fromisoformat(str(meta["retrieved_at"]))
        except (KeyError, ValueError):
            return True
        if retrieved_at.tzinfo is None:
            retrieved_at = retrieved_at.replace(tzinfo=UTC)
        age_hours = (self._clock() - retrieved_at).total_seconds() / 3600.0
        return age_hours > self._cache_max_age_hours


# ---------------------------------------------------------------------------
# Helpers bas niveau (inchangés pour compatibilité)
# ---------------------------------------------------------------------------
def _serialize(content: Any, *, pretty: bool = False) -> bytes:
    if pretty:
        text = json.dumps(content, indent=2, ensure_ascii=True, default=str)
    else:
        text = json.dumps(content, separators=(",", ":"), ensure_ascii=True, default=str)
    return text.encode("utf-8")


def _atomic_write(path: Path, content: bytes) -> None:
    tmp = path.with_name(f".tmp-{path.name}")
    tmp.write_bytes(content)
    os.replace(tmp, path)


def _read_json(path: Path) -> Any:
    decoded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(decoded, (list, dict)):
        raise ValueError(f"unexpected JSON shape: {path.name}")
    return decoded
