#!/usr/bin/env python
"""CLI commands for F1 PredictAI."""

from __future__ import annotations

import argparse
import sys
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


# Expose main functions for entry points
def main_build_dataset() -> int:
    return build_dataset_main(sys.argv[1:])


def main_predict_next_race() -> int:
    return predict_next_race_main(sys.argv[1:])
