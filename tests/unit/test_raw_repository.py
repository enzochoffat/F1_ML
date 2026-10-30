"""Tests for DATA-006 Raw Data Repository."""

from __future__ import annotations

import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from f1_predict.data.openf1_schemas import DataAvailability
from f1_predict.data.repository import (
    JsonRawDataRepository,
    RawDataDoc,
    RawDataMetadata,
    compute_checksum,
    compute_fingerprint,
)
from f1_predict.domain.race import RaceContext


@pytest.fixture
def temp_root() -> Path:
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp)


@pytest.fixture
def race_context() -> RaceContext:
    return RaceContext(
        season=2026,
        round=18,
        grand_prix="Singapore Grand Prix",
        country="Singapore",
        circuit="Marina Bay Street Circuit",
        start=datetime(2026, 10, 2, 10, 0, tzinfo=UTC),
        end=datetime(2026, 10, 5, 10, 0, tzinfo=UTC),
        has_sprint=False,
        prediction_timestamp=datetime(2026, 10, 1, 12, 0, tzinfo=UTC),
    )


@pytest.fixture
def repo(temp_root: Path) -> JsonRawDataRepository:
    return JsonRawDataRepository(
        temp_root,
        cache_max_age_hours=24.0,
        parquet_compression="zstd",
    )


@pytest.fixture
def sample_payload() -> list[dict[str, Any]]:
    return [
        {"driver": "VER", "lap": 1, "time": 90.5},
        {"driver": "NOR", "lap": 1, "time": 91.2},
        {"driver": "LEC", "lap": 1, "time": 90.8},
    ]


class TestComputeFingerprint:
    def test_fingerprint_is_stable(self) -> None:
        params = {"a": "1", "b": "2"}
        fp1 = compute_fingerprint(params)
        fp2 = compute_fingerprint(params)
        assert fp1 == fp2

    def test_fingerprint_order_independent(self) -> None:
        params1 = {"a": "1", "b": "2"}
        params2 = {"b": "2", "a": "1"}
        assert compute_fingerprint(params1) == compute_fingerprint(params2)

    def test_fingerprint_different_params(self) -> None:
        assert compute_fingerprint({"a": "1"}) != compute_fingerprint({"a": "2"})


class TestComputeChecksum:
    def test_checksum_consistent(self) -> None:
        data = b"test data"
        assert compute_checksum(data) == compute_checksum(data)

    def test_checksum_different_data(self) -> None:
        assert compute_checksum(b"data1") != compute_checksum(b"data2")


class TestRawDataMetadata:
    def test_to_dict_roundtrip(self) -> None:
        meta = RawDataMetadata(
            source="fastf1",
            endpoint="laps",
            params={"session": "FP1"},
            fingerprint="abc123",
            season=2026,
            race_id="2026-18",
            event_key="2026-singapore-grand-prix",
            session_name="FP1",
            session_key=12345,
            retrieved_at=datetime(2026, 10, 1, 12, 0, tzinfo=UTC),
            availability=DataAvailability.AVAILABLE,
            n_records=100,
            duration_ms=150.5,
            checksum="sha256...",
            format="parquet",
            columns=("driver", "lap", "time"),
        )
        d = meta.to_dict()
        restored = RawDataMetadata.from_dict(d)
        assert restored.source == meta.source
        assert restored.endpoint == meta.endpoint
        assert restored.format == meta.format
        assert restored.columns == meta.columns
        assert restored.retrieved_at == meta.retrieved_at


class TestJsonRawDataRepository:
    def test_save_load_json_roundtrip(
        self,
        repo: JsonRawDataRepository,
        race_context: RaceContext,
        sample_payload: list[dict[str, Any]],
    ) -> None:
        params = {"session": "FP1"}
        path = repo.save(
            source="fastf1",
            endpoint="laps",
            params=params,
            payload=sample_payload,
            race_context=race_context,
            session_name="FP1",
            availability=DataAvailability.AVAILABLE,
            format="json",
        )
        assert path.exists()
        assert path.suffix == ".json"

        meta_path = path.with_name(path.stem + ".meta.json")
        assert meta_path.exists()

        doc = repo.load("fastf1", "laps", params, race_context=race_context, session_name="FP1")
        assert doc is not None
        assert doc.payload == sample_payload
        assert doc.meta.source == "fastf1"
        assert doc.meta.endpoint == "laps"
        assert doc.meta.n_records == 3
        assert doc.meta.format == "json"

    def test_save_load_parquet_roundtrip(
        self, repo: JsonRawDataRepository, race_context: RaceContext
    ) -> None:
        params = {"session": "FP1"}
        df = pd.DataFrame(
            [
                {"driver": "VER", "lap": 1, "time": 90.5},
                {"driver": "NOR", "lap": 1, "time": 91.2},
            ]
        )

        path = repo.save(
            source="fastf1",
            endpoint="telemetry",
            params=params,
            payload=df,
            race_context=race_context,
            session_name="FP1",
            availability=DataAvailability.AVAILABLE,
            format="parquet",
        )
        assert path.exists()
        assert path.suffix == ".parquet"

        loaded_df = repo.load_parquet(
            "fastf1", "telemetry", params, race_context=race_context, session_name="FP1"
        )
        assert loaded_df is not None
        assert len(loaded_df) == 2
        assert list(loaded_df.columns) == ["driver", "lap", "time"]

    def test_auto_format_selection_json(
        self,
        repo: JsonRawDataRepository,
        race_context: RaceContext,
        sample_payload: list[dict[str, Any]],
    ) -> None:
        path = repo.save(
            source="fastf1",
            endpoint="drivers",
            params={"session": "FP1"},
            payload=sample_payload,
            race_context=race_context,
            session_name="FP1",
            availability=DataAvailability.AVAILABLE,
            format="auto",
        )
        assert path.suffix == ".json"

    def test_auto_format_selection_parquet_large(
        self, repo: JsonRawDataRepository, race_context: RaceContext
    ) -> None:
        large_payload = [{"i": i} for i in range(1500)]
        path = repo.save(
            source="fastf1",
            endpoint="laps",
            params={"session": "FP1"},
            payload=large_payload,
            race_context=race_context,
            session_name="FP1",
            availability=DataAvailability.AVAILABLE,
            format="auto",
        )
        assert path.suffix == ".parquet"

    def test_auto_format_selection_parquet_telemetry(
        self, repo: JsonRawDataRepository, race_context: RaceContext
    ) -> None:
        df = pd.DataFrame([{"x": 1.0} for _ in range(10)])
        path = repo.save(
            source="fastf1",
            endpoint="telemetry",
            params={"session": "FP1"},
            payload=df,
            race_context=race_context,
            session_name="FP1",
            availability=DataAvailability.AVAILABLE,
            format="auto",
        )
        assert path.suffix == ".parquet"

    def test_race_context_path_structure(
        self,
        repo: JsonRawDataRepository,
        race_context: RaceContext,
        sample_payload: list[dict[str, Any]],
    ) -> None:
        params = {"session": "FP1"}
        path = repo.save(
            source="openf1",
            endpoint="laps",
            params=params,
            payload=sample_payload,
            race_context=race_context,
            session_name="FP1",
            availability=DataAvailability.AVAILABLE,
        )
        # Structure: {root}/2026/2026-18/openf1/laps__FP1__{fingerprint}.json
        parts = path.parts
        assert "2026" in parts
        assert "2026-18" in parts
        assert "openf1" in parts
        assert path.name.startswith("laps__FP1__")
        assert path.name.endswith(".json")

    def test_session_canonical_names(
        self,
        repo: JsonRawDataRepository,
        race_context: RaceContext,
        sample_payload: list[dict[str, Any]],
    ) -> None:
        for session_name in [
            "FP1",
            "FP2",
            "FP3",
            "Qualifying",
            "Sprint",
            "Sprint Qualifying",
            "Race",
        ]:
            params = {"session": session_name}
            path = repo.save(
                source="fastf1",
                endpoint="laps",
                params=params,
                payload=sample_payload,
                race_context=race_context,
                session_name=session_name,
                availability=DataAvailability.AVAILABLE,
            )
            assert session_name.replace(" ", "_") in path.name

    def test_fingerprint_deduplication(
        self,
        repo: JsonRawDataRepository,
        race_context: RaceContext,
        sample_payload: list[dict[str, Any]],
    ) -> None:
        params = {"session": "FP1"}
        path1 = repo.save(
            source="fastf1",
            endpoint="laps",
            params=params,
            payload=sample_payload,
            race_context=race_context,
            session_name="FP1",
            availability=DataAvailability.AVAILABLE,
        )
        path2 = repo.save(
            source="fastf1",
            endpoint="laps",
            params=params,
            payload=sample_payload,
            race_context=race_context,
            session_name="FP1",
            availability=DataAvailability.AVAILABLE,
        )
        assert path1 == path2

    def test_checksum_validation(
        self,
        repo: JsonRawDataRepository,
        race_context: RaceContext,
        sample_payload: list[dict[str, Any]],
    ) -> None:
        params = {"session": "FP1"}
        repo.save(
            source="fastf1",
            endpoint="laps",
            params=params,
            payload=sample_payload,
            race_context=race_context,
            session_name="FP1",
            availability=DataAvailability.AVAILABLE,
        )

        # Corrupt the file
        payload_path = repo._find_candidate(
            race_context, "fastf1", "laps", "FP1", compute_fingerprint(params), "json"
        )
        assert payload_path is not None
        payload_path.write_bytes(b"corrupted data")

        doc = repo.load("fastf1", "laps", params, race_context=race_context, session_name="FP1")
        assert doc is None  # Should return None due to checksum mismatch

    def test_cache_expiry(
        self, temp_root: Path, race_context: RaceContext, sample_payload: list[dict[str, Any]]
    ) -> None:
        # Create repo with very short TTL and a controllable clock
        clock_time = [datetime(2026, 10, 1, 12, 0, 0, tzinfo=UTC)]

        def clock() -> datetime:
            return clock_time[0]

        repo = JsonRawDataRepository(
            temp_root,
            cache_max_age_hours=0.001,  # ~3.6 seconds
            clock=clock,
        )
        params = {"session": "FP1"}
        repo.save(
            source="fastf1",
            endpoint="laps",
            params=params,
            payload=sample_payload,
            race_context=race_context,
            session_name="FP1",
            availability=DataAvailability.AVAILABLE,
        )

        # Should be available immediately
        doc = repo.load("fastf1", "laps", params, race_context=race_context, session_name="FP1")
        assert doc is not None

        # Advance clock past expiry
        clock_time[0] = clock_time[0] + timedelta(hours=0.01)  # ~36 seconds

        # Should be expired
        doc = repo.load("fastf1", "laps", params, race_context=race_context, session_name="FP1")
        assert doc is None

    def test_list_available_filtering(
        self,
        repo: JsonRawDataRepository,
        race_context: RaceContext,
        sample_payload: list[dict[str, Any]],
    ) -> None:
        # Save multiple entries
        for endpoint in ["laps", "telemetry", "weather"]:
            for session in ["FP1", "Qualifying"]:
                repo.save(
                    source="fastf1",
                    endpoint=endpoint,
                    params={"session": session},
                    payload=sample_payload,
                    race_context=race_context,
                    session_name=session,
                    availability=DataAvailability.AVAILABLE,
                )

        all_items = repo.list_available(race_context=race_context)
        assert len(all_items) == 6

        fastf1_items = repo.list_available(race_context=race_context, source="fastf1")
        assert len(fastf1_items) == 6

        laps_items = repo.list_available(race_context=race_context, endpoint="laps")
        assert len(laps_items) == 2

        both = repo.list_available(race_context=race_context, source="fastf1", endpoint="laps")
        assert len(both) == 2

    def test_delete_expired(
        self, temp_root: Path, race_context: RaceContext, sample_payload: list[dict[str, Any]]
    ) -> None:
        # Use a fixed clock time
        clock_time = [datetime(2026, 10, 1, 12, 0, 0, tzinfo=UTC)]

        def clock() -> datetime:
            return clock_time[0]

        repo = JsonRawDataRepository(
            temp_root,
            cache_max_age_hours=24.0,
            clock=clock,
        )
        params = {"session": "FP1"}
        repo.save(
            source="fastf1",
            endpoint="laps",
            params=params,
            payload=sample_payload,
            race_context=race_context,
            session_name="FP1",
            availability=DataAvailability.AVAILABLE,
        )

        # Advance clock so the entry is "old"
        clock_time[0] = clock_time[0] + timedelta(hours=1.0)

        # Delete with very small max_age_hours should delete the entry
        deleted = repo.delete_expired(0.001)  # ~3.6 seconds
        assert deleted >= 1

        # Verify it's gone
        doc = repo.load("fastf1", "laps", params, race_context=race_context, session_name="FP1")
        assert doc is None

    def test_multiple_sources_coexist(
        self,
        repo: JsonRawDataRepository,
        race_context: RaceContext,
        sample_payload: list[dict[str, Any]],
    ) -> None:
        params = {"session": "FP1"}
        repo.save(
            source="openf1",
            endpoint="laps",
            params=params,
            payload=sample_payload,
            race_context=race_context,
            session_name="FP1",
            availability=DataAvailability.AVAILABLE,
        )
        repo.save(
            source="fastf1",
            endpoint="laps",
            params=params,
            payload=sample_payload,
            race_context=race_context,
            session_name="FP1",
            availability=DataAvailability.AVAILABLE,
        )
        repo.save(
            source="weather",
            endpoint="forecast",
            params=params,
            payload=sample_payload,
            race_context=race_context,
            session_name="FP1",
            availability=DataAvailability.AVAILABLE,
        )

        all_items = repo.list_available(race_context=race_context)
        sources = {item.source for item in all_items}
        assert sources == {"openf1", "fastf1", "weather"}

    def test_load_nonexistent_returns_none(
        self, repo: JsonRawDataRepository, race_context: RaceContext
    ) -> None:
        doc = repo.load(
            "fastf1",
            "nonexistent",
            {"session": "FP1"},
            race_context=race_context,
            session_name="FP1",
        )
        assert doc is None

        df = repo.load_parquet(
            "fastf1",
            "nonexistent",
            {"session": "FP1"},
            race_context=race_context,
            session_name="FP1",
        )
        assert df is None


class TestOpenF1RawStoreCompatibility:
    def test_openf1_raw_store_save_load(
        self, temp_root: Path, race_context: RaceContext, sample_payload: list[dict[str, Any]]
    ) -> None:
        from f1_predict.data.openf1_raw_store import JsonOpenF1RawStore

        store = JsonOpenF1RawStore(
            temp_root / "openf1_legacy",
            cache_max_age_hours=24.0,
        )

        retrieved_at = datetime.now(UTC)
        path = store.save(
            endpoint="laps",
            params={"session_key": "12345", "year": "2026", "meeting_key": "18"},
            payload=sample_payload,
            year=2026,
            meeting_key=18,
            session_key=12345,
            retrieved_at=retrieved_at,
            availability=DataAvailability.AVAILABLE,
        )
        assert path is not None

        doc = store.load(
            "laps", {"session_key": "12345", "year": "2026", "meeting_key": "18"}, session_key=12345
        )
        assert doc is not None
        assert doc.payload == sample_payload


class TestRawDataDoc:
    def test_raw_data_doc_creation(self, race_context: RaceContext) -> None:
        meta = RawDataMetadata(
            source="fastf1",
            endpoint="laps",
            params={"session": "FP1"},
            fingerprint="abc123",
            season=2026,
            race_id="2026-18",
            event_key="2026-singapore-grand-prix",
            session_name="FP1",
            retrieved_at=datetime.now(UTC),
            availability=DataAvailability.AVAILABLE,
            n_records=3,
            checksum="sha256...",
        )
        payload = [{"driver": "VER"}]
        doc = RawDataDoc(path=Path("/tmp/test.json"), meta=meta, payload=payload)
        assert doc.payload == payload
        assert doc.meta.source == "fastf1"
