from __future__ import annotations

import getpass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from f1_predict.config.logging import get_logger
from f1_predict.config.settings import DataSettings, get_settings
from f1_predict.data.calendar import RaceCalendar
from f1_predict.data.fastf1_client import FastF1Client, SessionNotAvailableError
from f1_predict.data.next_race import available_sessions_for, event_to_context, resolve_next_race
from f1_predict.data.openf1_client import OpenF1Client
from f1_predict.data.repository import RawDataRepository
from f1_predict.dataset.io import write_dataset_partition
from f1_predict.dataset.schema import (
    DATASET_VERSION,
    FEATURE_VERSION,
    MainDatasetRow,
)
from f1_predict.dataset.versioning import (
    DatasetRegistry,
    DatasetVersionMetadata,
    FeatureRegistry,
    FeatureVersionMetadata,
)
from f1_predict.domain.race import RaceContext
from f1_predict.domain.session import SessionState

if TYPE_CHECKING:
    from f1_predict.data.weather_client import WeatherClient
    from f1_predict.features.pipeline import FeaturePipeline


LOGGER = get_logger(__name__)


class DatasetBuilder:
    """Constructeur du dataset ML principal (DS-001 + DS-003)."""

    def __init__(
        self,
        calendar: RaceCalendar,
        fastf1_client: FastF1Client,
        openf1_client: OpenF1Client,
        weather_client: WeatherClient,
        feature_pipeline: FeaturePipeline,
        raw_store: RawDataRepository,
        settings: DataSettings | None = None,
        dataset_registry: DatasetRegistry | None = None,
        feature_registry: FeatureRegistry | None = None,
    ) -> None:
        self._calendar = calendar
        self._fastf1 = fastf1_client
        self._openf1 = openf1_client
        self._weather = weather_client
        self._features = feature_pipeline
        self._raw_store = raw_store
        self._settings = settings or get_settings().data
        self._logger = LOGGER
        self._fastf1_sessions_used: set[str] = set()
        self._openf1_sessions_used: set[str] = set()
        self._dataset_registry = dataset_registry or DatasetRegistry()
        self._feature_registry = feature_registry or FeatureRegistry()

    # ------------------------------------------------------------------
    # Construction dataset historique (DS-003)
    # ------------------------------------------------------------------
    def build_historical(
        self,
        seasons: list[int],
        *,
        dataset_version: str = DATASET_VERSION,
        feature_version: str = FEATURE_VERSION,
        output_dir: Path | None = None,
    ) -> pd.DataFrame:
        """
        Construit le dataset complet pour les saisons données.

        Returns:
            DataFrame concaténé de toutes les lignes (pour validation/tests)
        """
        if not self._feature_registry.validate_compatible_with_dataset(
            feature_version, dataset_version, self._dataset_registry
        ):
            raise ValueError(
                "feature_version "
                f"{feature_version} incompatible avec dataset_version {dataset_version}"
            )

        if not self._dataset_registry.get(dataset_version):
            self._dataset_registry.register(
                DatasetVersionMetadata(
                    version=dataset_version,
                    path=str(output_dir),
                    created_at=datetime.now(UTC),
                    created_by=getpass.getuser(),
                    description="Auto-registered during build",
                )
            )

        if not self._feature_registry.get(feature_version):
            self._feature_registry.register(
                FeatureVersionMetadata(
                    version=feature_version,
                    created_at=datetime.now(UTC),
                    created_by=getpass.getuser(),
                    description="Auto-registered during build",
                )
            )

        output_dir = output_dir or Path(self._settings.processed_dir) / f"dataset_{dataset_version}"
        output_dir.mkdir(parents=True, exist_ok=True)

        all_rows: list[MainDatasetRow] = []

        for season in seasons:
            self._logger.info("dataset.build.season.start", season=season)
            calendar_events = self._calendar.get_season_calendar(season)

            for event in calendar_events:
                # Ne traiter que les GP terminés (POST_RACE)
                race_context = self._build_race_context(event, SessionState.POST_RACE)
                rows = self._build_rows_for_race(
                    race_context=race_context,
                    dataset_version=dataset_version,
                    feature_version=feature_version,
                    is_training=True,
                )
                if rows:
                    all_rows.extend(rows)

                    # Écrire partition par partition
                    write_dataset_partition(
                        rows=rows,
                        output_dir=output_dir,
                        dataset_version=dataset_version,
                        feature_version=feature_version,
                    )

        self._logger.info("dataset.build.historical.done", total_rows=len(all_rows))
        return pd.DataFrame([r.model_dump() for r in all_rows])

    def build_historical_incremental(
        self,
        seasons: list[int],
        *,
        dataset_version: str = DATASET_VERSION,
        feature_version: str = FEATURE_VERSION,
        output_dir: Path | None = None,
    ) -> pd.DataFrame:
        """Ne traite que les (season, round) sans partition existante."""
        if not self._feature_registry.validate_compatible_with_dataset(
            feature_version, dataset_version, self._dataset_registry
        ):
            raise ValueError(
                "feature_version "
                f"{feature_version} incompatible avec dataset_version {dataset_version}"
            )

        if not self._dataset_registry.get(dataset_version):
            self._dataset_registry.register(
                DatasetVersionMetadata(
                    version=dataset_version,
                    path=str(output_dir),
                    created_at=datetime.now(UTC),
                    created_by=getpass.getuser(),
                    description="Auto-registered during build",
                )
            )

        if not self._feature_registry.get(feature_version):
            self._feature_registry.register(
                FeatureVersionMetadata(
                    version=feature_version,
                    created_at=datetime.now(UTC),
                    created_by=getpass.getuser(),
                    description="Auto-registered during build",
                )
            )

        output_dir = output_dir or Path(self._settings.processed_dir) / f"dataset_{dataset_version}"

        # 1. Lister partitions existantes
        existing: set[tuple[int, int]] = set()
        if output_dir.exists():
            for season_dir in output_dir.glob("season=*"):
                season = int(season_dir.name.split("=")[1])
                for round_dir in season_dir.glob("round=*"):
                    round_num = int(round_dir.name.split("=")[1])
                    existing.add((season, round_num))

        self._logger.info("dataset.build.incremental.start", existing=len(existing))

        all_rows: list[MainDatasetRow] = []

        for season in seasons:
            calendar_events = self._calendar.get_season_calendar(season)
            for event in calendar_events:
                if (season, event.round) in existing:
                    self._logger.debug(
                        "dataset.build.skip_existing", season=season, round=event.round
                    )
                    continue

                race_context = self._build_race_context(event, SessionState.POST_RACE)
                rows = self._build_rows_for_race(
                    race_context=race_context,
                    dataset_version=dataset_version,
                    feature_version=feature_version,
                    is_training=True,
                )
                if rows:
                    all_rows.extend(rows)
                    write_dataset_partition(
                        rows=rows,
                        output_dir=output_dir,
                        dataset_version=dataset_version,
                        feature_version=feature_version,
                    )

        self._logger.info(
            "dataset.build.incremental.done",
            total_rows=len(all_rows),
            new_races=len(all_rows) // 20,
        )
        return pd.DataFrame([r.model_dump() for r in all_rows])

    # ------------------------------------------------------------------
    # Construction ligne inférence (PRED-001)
    # ------------------------------------------------------------------
    def build_inference(
        self,
        race_context: RaceContext,
        *,
        dataset_version: str = DATASET_VERSION,
        feature_version: str = FEATURE_VERSION,
        output_path: Path | None = None,
    ) -> list[MainDatasetRow]:
        """
        Construit les lignes pour le prochain GP (inférence temps réel).
        Retourne une liste (un par pilote).
        """
        if not self._feature_registry.validate_compatible_with_dataset(
            feature_version, dataset_version, self._dataset_registry
        ):
            raise ValueError(
                "feature_version "
                f"{feature_version} incompatible avec dataset_version {dataset_version}"
            )

        self._logger.info("dataset.build.inference.start", **race_context.to_log_dict())

        if not self._dataset_registry.get(dataset_version):
            self._dataset_registry.register(
                DatasetVersionMetadata(
                    version=dataset_version,
                    path=str(output_path),
                    created_at=datetime.now(UTC),
                    created_by=getpass.getuser(),
                    description="Auto-registered during build",
                )
            )

        if not self._feature_registry.get(feature_version):
            self._feature_registry.register(
                FeatureVersionMetadata(
                    version=feature_version,
                    created_at=datetime.now(UTC),
                    created_by=getpass.getuser(),
                    description="Auto-registered during build",
                )
            )

        rows = self._build_rows_for_race(
            race_context=race_context,
            dataset_version=dataset_version,
            feature_version=feature_version,
            is_training=False,
        )

        if not rows:
            raise RuntimeError(f"Failed to build inference rows for {race_context.race_id}")

        if output_path:
            write_dataset_partition(
                rows=rows,
                output_dir=output_path.parent,
                dataset_version=dataset_version,
                feature_version=feature_version,
                filename=output_path.name,
            )

        self._logger.info(
            "dataset.build.inference.done",
            race_id=race_context.race_id,
            n_rows=len(rows),
        )
        return rows

    def build_inference_next_race(
        self,
        *,
        dataset_version: str = DATASET_VERSION,
        feature_version: str = FEATURE_VERSION,
        output_path: Path | None = None,
    ) -> list[MainDatasetRow] | None:
        """Résout le prochain GP et construit l'inférence."""
        race_context = resolve_next_race(self._calendar)
        if race_context is None:
            self._logger.warning("dataset.build.no_next_race")
            return None
        return self.build_inference(
            race_context,
            dataset_version=dataset_version,
            feature_version=feature_version,
            output_path=output_path,
        )

    # ------------------------------------------------------------------
    # Logique commune
    # ------------------------------------------------------------------
    def _build_race_context(self, event, state: SessionState) -> RaceContext:
        available = available_sessions_for(event)
        completed = available if state == SessionState.POST_RACE else ()

        now = event.end if state == SessionState.POST_RACE else datetime.now(UTC)
        pred_ts = datetime.now(UTC) if state != SessionState.POST_RACE else event.end
        return event_to_context(
            event=event,
            now=now,
            current_state=state,
            completed_sessions=completed,
            prediction_timestamp=pred_ts,
        )

    def _build_rows_for_race(
        self,
        race_context: RaceContext,
        dataset_version: str,
        feature_version: str,
        is_training: bool,
    ) -> list[MainDatasetRow]:
        """Construit les lignes complètes pour un (season, round) × tous les pilotes."""

        # 1. Récupérer pilotes engagés
        drivers = self._get_drivers_for_race(race_context)
        if not drivers:
            self._logger.warning("dataset.no_drivers", race_id=race_context.race_id)
            return []

        # 2. Ensure all sessions are loaded for historical races (for target + features)
        if is_training:
            # Load all sessions that have laps data
            for session_name in ("FP1", "FP2", "FP3", "Qualifying", "Race"):
                try:
                    self._fastf1.get_session(
                        race_context.season,
                        race_context.round,
                        session_name,
                        load_laps=True,
                        load_telemetry=False,
                        load_weather=False,
                    )
                except SessionNotAvailableError:
                    self._logger.debug(
                        "session.not_available",
                        session=session_name,
                        race_id=race_context.race_id,
                    )
                    continue

        # 3. Target (seulement si is_training et POST_RACE)
        if is_training:
            target_data, target_available_at = self._build_target(race_context)
        else:
            target_data, target_available_at = {}, None

        # 3. Features statiques (driver, constructor, circuit)
        driver_feats, driver_available_at = self._features.compute_driver_features(
            drivers=drivers,
            race_context=race_context,
            as_of=race_context.prediction_timestamp,
        )
        constructor_feats, constructor_available_at = self._features.compute_constructor_features(
            drivers=drivers,
            race_context=race_context,
            as_of=race_context.prediction_timestamp,
        )
        circuit_feats, circuit_available_at = self._features.compute_circuit_features(
            drivers=drivers,
            race_context=race_context,
            as_of=race_context.prediction_timestamp,
        )

        # 4. Features week-end (selon sessions disponibles)
        weekend_feats, weekend_available_at = self._features.compute_weekend_features(
            drivers=drivers,
            race_context=race_context,
            available_sessions=race_context.available_sessions,
        )

        # 5. Météo
        weather_feats, weather_available_at = self._features.compute_weather_features(
            race_context=race_context,
            as_of=race_context.prediction_timestamp,
        )

        # 6. Recent form
        recent_form_feats, recent_form_available_at = self._features.compute_recent_form(
            drivers=drivers,
            race_context=race_context,
            as_of=race_context.prediction_timestamp,
        )

        # Collecter sessions utilisées
        fastf1_used: set[str] = self._fastf1_sessions_used
        openf1_used: set[str] = self._openf1_sessions_used
        # Reset pour prochaine course
        self._fastf1_sessions_used = set()
        self._openf1_sessions_used = set()

        # 6. Assembler chaque pilote
        rows: list[MainDatasetRow] = []
        for driver in drivers:
            driver_code = driver.get("name_acronym") or driver.get("broadcast_name", "")[:3].upper()
            if len(driver_code) != 3:
                continue

            row_data = {
                "season": race_context.season,
                "round": race_context.round,
                "driver_code": driver_code,
                "driver_number": driver.get("driver_number"),
                "dataset_version": dataset_version,
                "feature_version": feature_version,
                "grand_prix": race_context.grand_prix,
                "country": race_context.country,
                "circuit": race_context.circuit,
                "has_sprint": race_context.has_sprint,
                "event_format": "sprint" if race_context.has_sprint else "conventional",
                "race_start_utc": race_context.start,
                "race_end_utc": race_context.end,
                "prediction_timestamp": race_context.prediction_timestamp,
                "session_state": race_context.current_state.value,
                **target_data.get(driver_code, {}),
                **driver_feats.get(driver_code, {}),
                **constructor_feats.get(driver_code, {}),
                **circuit_feats.get(driver_code, {}),
                **weekend_feats.get(driver_code, {}),
                **recent_form_feats.get(driver_code, {}),
                **weather_feats,
                "data_retrieved_at": datetime.now(UTC),
                "fastf1_sessions_used": sorted(fastf1_used),
                "openf1_sessions_used": sorted(openf1_used),
                "weather_source": "open-meteo",
                # DS-004: Disponibilité temporelle
                "driver_features_available_at": driver_available_at,
                "constructor_features_available_at": constructor_available_at,
                "circuit_features_available_at": circuit_available_at,
                "weekend_features_available_at": weekend_available_at,
                "weather_features_available_at": weather_available_at,
                "recent_form_available_at": recent_form_available_at,
                "target_available_at": target_available_at,
            }

            try:
                row = MainDatasetRow.model_validate(row_data)
                rows.append(row)
            except Exception as e:
                self._logger.error(
                    "dataset.row.validation_failed",
                    driver=driver_code,
                    error=str(e),
                )
                continue

        return rows

    def _get_drivers_for_race(self, race_context: RaceContext) -> list[dict]:
        """Récupère pilotes engagés via raw_store (FastF1 FP1 drivers) + fallback OpenF1."""
        # 1. Essayer raw_store (FastF1 drivers endpoint)
        doc = self._raw_store.load(
            source="fastf1",
            endpoint="drivers",
            params={"session": "FP1"},
            race_context=race_context,
            session_name="FP1",
        )
        if doc and doc.payload:
            # Use abbreviation from FastF1 (saved by FastF1Client), fallback to derivation
            for d in doc.payload:
                abbr = d.get("abbreviation", "")
                broadcast = d.get("broadcast_name", "")
                if abbr and len(abbr) == 3 and abbr.isalpha():
                    d["name_acronym"] = abbr.upper()
                else:
                    # Fallback: derive from broadcast_name
                    broadcast_clean = "".join(c for c in d.get("broadcast_name", "") if c.isalpha())
                    d["name_acronym"] = broadcast_clean[:3].upper()
            self._logger.debug(
                "dataset.drivers.from_raw_store", race_id=race_context.race_id, n=len(doc.payload)
            )
            return doc.payload

        # 2. Fallback OpenF1 (requires session_key, skip for now - use FastF1)
        # TODO: implement when session_key resolution is available
        self._logger.debug("dataset.drivers.skip_openf1_fallback")

        # 3. Dernier recours: FastF1 direct (avec warning)
        self._logger.warning("dataset.drivers.fallback_fastf1_direct", race_id=race_context.race_id)
        try:
            session = self._fastf1.get_session(
                race_context.season,
                race_context.round,
                "FP1",
                load_laps=False,
                load_telemetry=False,
                load_weather=False,
            )
            drivers = []
            for driver_info in session.drivers:
                # driver_info is FastF1DriverInfo model, use attributes directly
                broadcast = driver_info.broadcast_name or ""
                abbr = driver_info.abbreviation or ""
                if abbr and len(abbr) == 3 and abbr.isalpha():
                    name_acronym = abbr.upper()
                else:
                    # Derive from broadcast name: keep only letters, take first 3
                    name_acronym = "".join(c for c in broadcast if c.isalpha())[:3].upper()
                drivers.append(
                    {
                        "driver_number": driver_info.driver_number,
                        "broadcast_name": broadcast,
                        "name_acronym": name_acronym,
                        "team_name": driver_info.team_name or "",
                    }
                )
            if not hasattr(self, "_fastf1_sessions_used"):
                self._fastf1_sessions_used = set()
            self._fastf1_sessions_used.add("FP1")
            return drivers
        except Exception as e:
            self._logger.warning("dataset.drivers.fastf1_failed", error=str(e))
            return []

    def _build_target(self, race_context: RaceContext) -> tuple[dict[str, dict], datetime | None]:
        """Construit target depuis raw_store (Race results).

        Retourne (target_dict, target_available_at) où target_available_at
        = race_end pour POST_RACE.
        """
        target: dict[str, dict] = {}
        doc = self._raw_store.load(
            source="fastf1",
            endpoint="results",
            params={"session": "Race"},
            race_context=race_context,
            session_name="Race",
        )
        if not doc or not doc.payload:
            self._logger.warning("dataset.target.no_raw_data", race_id=race_context.race_id)
            return target, None

        results_df = doc.payload
        for r in results_df:
            code = r.get("Abbreviation", "").upper()
            pos_raw = r.get("Position")
            pos: int | None = int(pos_raw) if pos_raw is not None and pd.notna(pos_raw) else None
            status = str(r.get("Status", "")).lower()

            dnf = "accident" in status or "mechanical" in status or "retired" in status
            dns = "did not start" in status
            dsq = "disqualified" in status

            # Only set finishing_position if driver actually finished (not DNF/DNS/DSQ)
            if dnf or dns or dsq:
                pos = None

            target[code] = {
                "finishing_position": pos,
                "dnf": dnf,
                "dns": dns,
                "dsq": dsq,
                "podium": (pos <= 3) if pos is not None else False,
                "top5": (pos <= 5) if pos is not None else False,
                "winner": (pos == 1) if pos is not None else False,
            }

        # Track session usage
        if not hasattr(self, "_fastf1_sessions_used"):
            self._fastf1_sessions_used = set()
        self._fastf1_sessions_used.add("Race")

        # Target disponible à la fin de la course
        is_post_race = race_context.current_state.value == "POST_RACE"
        target_available_at = race_context.end if is_post_race else None

        return target, target_available_at
