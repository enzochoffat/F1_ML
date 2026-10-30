#!/usr/bin/env python
"""CLI pour construire le dataset ML (DS-001, DS-003)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from f1_predict.config.logging import configure_logging, get_logger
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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build F1 ML dataset")
    p.add_argument("--seasons", nargs="+", type=int, help="Saisons à traiter (ex: 2023 2024)")
    p.add_argument("--season", type=int, help="Saison unique (alias --seasons)")
    p.add_argument(
        "--next-race", action="store_true", help="Générer ligne inférence pour prochain GP"
    )
    p.add_argument("--incremental", action="store_true", help="Ne traiter que les GP manquants")
    p.add_argument("--dataset-version", default="v1", help="Version dataset (défaut: v1)")
    p.add_argument("--feature-version", default="v1", help="Version features (défaut: v1)")
    p.add_argument("--output", type=Path, help="Fichier sortie pour --next-race")
    p.add_argument("--config-dir", type=Path, default=Path("configs"), help="Répertoire configs")
    return p


def main() -> int:
    configure_logging()
    args = build_parser().parse_args()

    settings = get_settings()
    data_settings = settings.data

    # Calendar provider (static + cache + fastf1 fallback)
    static_provider = StaticCalendarProvider(data_settings.raw_dir / "calendar")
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

    # Clients données
    fastf1_client = FastF1Client(
        cache_dir=Path(data_settings.cache_dir),
        cache_enabled=data_settings.fastf1_cache_enabled,
        calendar=calendar,
        raw_store=raw_store,
    )
    openf1_client = OpenF1Client.from_settings(settings)

    # FeaturePipeline et WeatherClient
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

    output_dir = Path(data_settings.processed_dir) / f"dataset_{args.dataset_version}"

    if args.next_race:
        # Inférence prochain GP
        race_context = resolve_next_race(calendar)
        if race_context is None:
            LOGGER.error("No next race found")
            return 1

        out_path = args.output or (output_dir / "inference_latest.parquet")
        builder.build_inference(
            race_context,
            dataset_version=args.dataset_version,
            feature_version=args.feature_version,
            output_path=out_path,
        )
        print(f"Inference rows written to {out_path}")
        return 0

    # Historique
    seasons = args.seasons or ([args.season] if args.season else [data_settings.season])

    if args.incremental:
        builder.build_historical_incremental(
            seasons=seasons,
            dataset_version=args.dataset_version,
            feature_version=args.feature_version,
            output_dir=output_dir,
        )
    else:
        builder.build_historical(
            seasons=seasons,
            dataset_version=args.dataset_version,
            feature_version=args.feature_version,
            output_dir=output_dir,
        )
    print(f"Historical dataset written to {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
