from pathlib import Path

from f1_predict.config import configure_logging, get_logger, get_settings
from f1_predict.data.calendar import RaceCalendar, StaticCalendarProvider
from f1_predict.data.next_race import resolve_next_race


def main() -> None:
    settings = get_settings()
    configure_logging(settings=settings)
    logger = get_logger(__name__)
    logger.info("startup", env=settings.app.env, log_level=settings.app.log_level)

    provider = StaticCalendarProvider(Path(settings.data.raw_dir))
    calendar = RaceCalendar(provider, data_settings=settings.data)
    ctx = resolve_next_race(calendar)

    if ctx is None:
        logger.warning("next_race.empty", season=settings.data.season)
        print("Aucun prochain Grand Prix trouvé dans le calendrier connu.")
        return
    logger.info("next_race.found", **ctx.to_log_dict())
    print(f"Prochain GP : {ctx.grand_prix} ({ctx.race_id}) — {ctx.circuit}, {ctx.country}")
    print(
        f"État : {ctx.current_state.value} | Sprint : {ctx.has_sprint}"
        f" | Fenêtre : {ctx.start.isoformat()} -> {ctx.end.isoformat()}"
    )


if __name__ == "__main__":
    main()
