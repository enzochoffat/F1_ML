from f1_predict.config import configure_logging, get_logger, get_settings


def main() -> None:
    settings = get_settings()
    configure_logging(settings=settings)
    logger = get_logger(__name__)
    logger.info("startup", env=settings.app.env, log_level=settings.app.log_level)


if __name__ == "__main__":
    main()
