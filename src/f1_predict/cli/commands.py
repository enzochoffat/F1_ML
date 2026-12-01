#!/usr/bin/env python
"""CLI commands for F1 PredictAI."""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from f1_predict.config.logging import get_logger
from f1_predict.config.settings import get_settings
from f1_predict.data.calendar import (
    CachedCalendarProvider,
    FastF1CalendarProvider,
    RaceCalendar,
    StaticCalendarProvider,
)
from f1_predict.data.fastf1_client import FastF1Client
from f1_predict.data.next_race import resolve_next_race
from f1_predict.data.openf1_client import OpenF1Client
from f1_predict.data.repository import JsonRawDataRepository
from f1_predict.data.weather_client import WeatherClient
from f1_predict.dataset.builder import DatasetBuilder
from f1_predict.dataset.versioning import (
    DatasetRegistry,
    DatasetVersionMetadata,
    FeatureRegistry,
    FeatureVersionMetadata,
)
from f1_predict.features.pipeline import FeaturePipeline

LOGGER = get_logger(__name__)


def _build_dependencies():
    """Build all shared dependencies."""
    settings = get_settings()
    data_settings = settings.data

    # Calendar provider (static + cache + fastf1 fallback)
    StaticCalendarProvider(data_settings.raw_dir / "calendar")
    fastf1_provider = FastF1CalendarProvider(
        cache_dir=Path(data_settings.cache_dir),
        cache_enabled=data_settings.fastf1_cache_enabled,
    )
    cached_provider = CachedCalendarProvider(
        fastf1_provider,
        cache_dir=Path(data_settings.cache_dir) / "calendar_cache",
    )
    calendar = RaceCalendar(cached_provider)

    # Raw store
    raw_store = JsonRawDataRepository(
        root=Path(data_settings.raw_dir),
        cache_max_age_hours=data_settings.openf1_cache_max_age_hours,
    )

    # Data clients
    fastf1_client = FastF1Client(
        cache_dir=Path(data_settings.cache_dir),
        cache_enabled=data_settings.fastf1_cache_enabled,
        calendar=calendar,
        raw_store=raw_store,
    )
    openf1_client = OpenF1Client.from_settings(settings)

    # FeaturePipeline and WeatherClient
    weather_client = WeatherClient(raw_store=raw_store, settings=data_settings)
    feature_pipeline = FeaturePipeline(
        fastf1_client=fastf1_client,
        openf1_client=openf1_client,
        raw_store=raw_store,
        weather_client=weather_client,
        calendar=calendar,
        settings=data_settings,
    )

    builder = DatasetBuilder(
        calendar=calendar,
        fastf1_client=fastf1_client,
        openf1_client=openf1_client,
        weather_client=weather_client,
        feature_pipeline=feature_pipeline,
        raw_store=raw_store,
        settings=data_settings,
    )

    return builder, data_settings


def version_main(args: list[str]) -> int:
    """Manage dataset/feature versions."""
    parser = argparse.ArgumentParser(description="Manage dataset and feature versions")
    subparsers = parser.add_subparsers(dest="action", required=True)

    # list
    list_p = subparsers.add_parser("list", help="List versions")
    list_p.add_argument(
        "--type", choices=["dataset", "feature"], default="dataset", help="Registry type"
    )
    list_p.add_argument(
        "--status", choices=["available", "deprecated", "archived"], help="Filter by status"
    )

    # create
    create_p = subparsers.add_parser("create", help="Create new version")
    create_p.add_argument(
        "--type", choices=["dataset", "feature"], default="dataset", help="Registry type"
    )
    create_p.add_argument(
        "version", help="Version identifier (e.g., dataset_v2, feature_v2)"
    )
    create_p.add_argument("--description", required=True, help="Description/changelog")
    create_p.add_argument(
        "--path", help="Path for dataset version (required for dataset)"
    )
    create_p.add_argument(
        "--requires-cols", help="Comma-separated required columns (for feature)"
    )

    # describe
    describe_p = subparsers.add_parser("describe", help="Show version details")
    describe_p.add_argument(
        "--type", choices=["dataset", "feature"], default="dataset", help="Registry type"
    )
    describe_p.add_argument("version", help="Version identifier")

    # latest
    latest_p = subparsers.add_parser("latest", help="Show latest version")
    latest_p.add_argument(
        "--type", choices=["dataset", "feature"], default="dataset", help="Registry type"
    )

    parsed = parser.parse_args(args)

    if parsed.type == "dataset":
        registry = DatasetRegistry()  # type: ignore[assignment]
    else:
        registry = FeatureRegistry()  # type: ignore[assignment]

    if parsed.action == "list":
        items = registry.list(status=parsed.status)
        if not items:
            print("No versions found")
            return 0
        for item in items:
            status = getattr(item, "status", "available")
            print(f"{item.version}\t{status}\t{item.created_at.isoformat()}\t{item.description}")
        return 0

    if parsed.action == "latest":
        item = registry.latest()  # type: ignore[assignment]
        if item:
            print(f"{item.version}\t{item.created_at.isoformat()}\t{item.description}")
        else:
            print("No versions found")
        return 0

    if parsed.action == "describe":
        item = registry.get(parsed.version)  # type: ignore[assignment]
        if not item:
            print(f"Version {parsed.version} not found")
            return 1
        print(json.dumps(item.to_dict(), indent=2, default=str))
        return 0

    if parsed.action == "create":
        if parsed.type == "dataset":
            if not parsed.path:
                print("--path required for dataset version")
                return 1
            meta = DatasetVersionMetadata(
                version=parsed.version,
                path=parsed.path,
                created_at=datetime.now(UTC),
                created_by=getpass.getuser(),
                description=parsed.description,
            )
        else:
            requires = (
                [c.strip() for c in parsed.requires_cols.split(",")]
                if parsed.requires_cols
                else []
            )
            meta = FeatureVersionMetadata(  # type: ignore[assignment]
                version=parsed.version,
                created_at=datetime.now(UTC),
                created_by=getpass.getuser(),
                description=parsed.description,
                required_dataset_columns=requires,
            )
        try:
            registry.register(meta)  # type: ignore[arg-type]
            print(f"Registered {parsed.version}")
        except ValueError as e:
            print(f"Error: {e}")
            return 1
        return 0

    return 0


def build_dataset_main(args: list[str]) -> int:
    """Build dataset command."""
    parser = argparse.ArgumentParser(description="Build F1 ML dataset")
    parser.add_argument("--seasons", nargs="+", type=int, help="Saisons")
    parser.add_argument("--season", type=int, help="Saison unique")
    parser.add_argument("--incremental", action="store_true", help="GP manquants seulement")
    parser.add_argument("--dataset-version", default="v1", help="Version dataset")
    parser.add_argument("--feature-version", default="v1", help="Version features")
    parser.add_argument("--output", type=Path, help="Fichier sortie --next-race")
    parsed = parser.parse_args(args)

    builder, data_settings = _build_dependencies()
    output_dir = Path(data_settings.processed_dir) / f"dataset_{parsed.dataset_version}"

    seasons = parsed.seasons or ([parsed.season] if parsed.season else [data_settings.season])

    if parsed.incremental:
        builder.build_historical_incremental(
            seasons=seasons,
            dataset_version=parsed.dataset_version,
            feature_version=parsed.feature_version,
            output_dir=output_dir,
        )
    else:
        builder.build_historical(
            seasons=seasons,
            dataset_version=parsed.dataset_version,
            feature_version=parsed.feature_version,
            output_dir=output_dir,
        )
    print(f"Historical dataset written to {output_dir}")
    return 0


def predict_next_race_main(args: list[str]) -> int:
    """Predict next race command."""
    parser = argparse.ArgumentParser(description="Predict next race")
    parser.add_argument("--dataset-version", default="v1", help="Version dataset (défaut: v1)")
    parser.add_argument("--feature-version", default="v1", help="Version features (défaut: v1)")
    parser.add_argument("--output", type=Path, help="Fichier sortie")
    parsed = parser.parse_args(args)

    builder, data_settings = _build_dependencies()
    output_dir = Path(data_settings.processed_dir) / f"dataset_{parsed.dataset_version}"

    race_context = resolve_next_race(builder._calendar)
    if race_context is None:
        LOGGER.error("No next race found")
        return 1

    out_path = parsed.output or (output_dir / "inference_latest.parquet")
    builder.build_inference(
        race_context,
        dataset_version=parsed.dataset_version,
        feature_version=parsed.feature_version,
        output_path=out_path,
    )
    print(f"Inference rows written to {out_path}")
    return 0


def main() -> int:
    """Main entry point with subcommands."""
    parser = argparse.ArgumentParser(description="F1 PredictAI CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # build-dataset
    build_p = subparsers.add_parser("build-dataset", help="Build historical dataset")
    build_p.add_argument("--seasons", nargs="+", type=int, help="Saisons")
    build_p.add_argument("--season", type=int, help="Saison unique")
    build_p.add_argument("--incremental", action="store_true", help="GP manquants seulement")
    build_p.add_argument("--dataset-version", default="v1", help="Version dataset")
    build_p.add_argument("--feature-version", default="v1", help="Version features")
    build_p.add_argument("--output", type=Path, help="Fichier sortie --next-race")

    # predict-next
    pred_p = subparsers.add_parser("predict-next", help="Predict next race")
    pred_p.add_argument("--dataset-version", default="v1", help="Version dataset (défaut: v1)")
    pred_p.add_argument("--feature-version", default="v1", help="Version features (défaut: v1)")
    pred_p.add_argument("--output", type=Path, help="Fichier sortie")

    # version
    ver_p = subparsers.add_parser("version", help="Manage dataset/feature versions")
    ver_sub = ver_p.add_subparsers(dest="version_action", required=True)

    ver_list = ver_sub.add_parser("list", help="List versions")
    ver_list.add_argument("--type", choices=["dataset", "feature"], default="dataset")
    ver_list.add_argument("--status", choices=["available", "deprecated", "archived"])

    ver_create = ver_sub.add_parser("create", help="Create new version")
    ver_create.add_argument("--type", choices=["dataset", "feature"], default="dataset")
    ver_create.add_argument("version", help="Version identifier (e.g., dataset_v2, feature_v2)")
    ver_create.add_argument("--description", required=True, help="Description/changelog")
    ver_create.add_argument("--path", help="Path for dataset version (required for dataset)")
    ver_create.add_argument(
        "--requires-cols", help="Comma-separated required columns (for feature)"
    )

    ver_describe = ver_sub.add_parser("describe", help="Show version details")
    ver_describe.add_argument("--type", choices=["dataset", "feature"], default="dataset")
    ver_describe.add_argument("version", help="Version identifier")

    ver_latest = ver_sub.add_parser("latest", help="Show latest version")
    ver_latest.add_argument("--type", choices=["dataset", "feature"], default="dataset")

    parsed = parser.parse_args(sys.argv[1:])

    if parsed.command == "build-dataset":
        return build_dataset_main(sys.argv[2:])
    elif parsed.command == "predict-next":
        return predict_next_race_main(sys.argv[2:])
    elif parsed.command == "version":
        # Re-parse with version parser
        version_parser = argparse.ArgumentParser(description="Manage dataset and feature versions")
        version_sub = version_parser.add_subparsers(dest="action", required=True)

        # list
        lv = version_sub.add_parser("list")
        lv.add_argument("--type", choices=["dataset", "feature"], default="dataset")
        lv.add_argument("--status", choices=["available", "deprecated", "archived"])

        # create
        cv = version_sub.add_parser("create")
        cv.add_argument("--type", choices=["dataset", "feature"], default="dataset")
        cv.add_argument("version")
        cv.add_argument("--description", required=True)
        cv.add_argument("--path")
        cv.add_argument("--requires-cols")

        # describe
        dv = version_sub.add_parser("describe")
        dv.add_argument("--type", choices=["dataset", "feature"], default="dataset")
        dv.add_argument("version")

        # latest
        latv = version_sub.add_parser("latest")
        latv.add_argument("--type", choices=["dataset", "feature"], default="dataset")

        version_parsed = version_parser.parse_args(sys.argv[3:])

        if version_parsed.type == "dataset":
            registry = DatasetRegistry()  # type: ignore[assignment]
        else:
            registry = FeatureRegistry()  # type: ignore[assignment]

        if version_parsed.action == "list":
            items = registry.list(status=version_parsed.status)
            if not items:
                print("No versions found")
                return 0
            for item in items:
                status = getattr(item, "status", "available")
                print(f"{item.version}\t{status}\t{item.created_at.isoformat()}\t{item.description}")
            return 0

        if version_parsed.action == "latest":
            item = registry.latest()  # type: ignore[assignment]
            if item:
                print(f"{item.version}\t{item.created_at.isoformat()}\t{item.description}")
            else:
                print("No versions found")
            return 0

        if version_parsed.action == "describe":
            item = registry.get(version_parsed.version)  # type: ignore[assignment]
            if not item:
                print(f"Version {version_parsed.version} not found")
                return 1
            print(json.dumps(item.to_dict(), indent=2, default=str))
            return 0

        if version_parsed.action == "create":
            if version_parsed.type == "dataset":
                if not version_parsed.path:
                    print("--path required for dataset version")
                    return 1
                meta = DatasetVersionMetadata(
                    version=version_parsed.version,
                    path=version_parsed.path,
                    created_at=datetime.now(UTC),
                    created_by=getpass.getuser(),
                    description=version_parsed.description,
                )
            else:
                requires = (
                    [c.strip() for c in version_parsed.requires_cols.split(",")]
                    if version_parsed.requires_cols
                    else []
                )
                meta = FeatureVersionMetadata(  # type: ignore[assignment]
                    version=version_parsed.version,
                    created_at=datetime.now(UTC),
                    created_by=getpass.getuser(),
                    description=version_parsed.description,
                    required_dataset_columns=requires,
                )
            try:
                registry.register(meta)  # type: ignore[arg-type]
                print(f"Registered {version_parsed.version}")
            except ValueError as e:
                print(f"Error: {e}")
                return 1
            return 0

    return 0


# Expose main functions for entry points
def main_build_dataset() -> int:
    return build_dataset_main(sys.argv[1:])


def main_predict_next_race() -> int:
    return predict_next_race_main(sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())

