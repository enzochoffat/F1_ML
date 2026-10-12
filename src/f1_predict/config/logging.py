from __future__ import annotations

import contextlib
import logging
import logging.handlers
import sys
from collections.abc import MutableMapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import structlog

if TYPE_CHECKING:
    from f1_predict.config.settings import Settings

_CONFIGURED = False
_VALID_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
_LEVEL_NUMBERS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
}
_DEFAULT_MAX_BYTES = 5_000_000  # 5 Mo
_DEFAULT_BACKUP_COUNT = 3


def _resolve_level(level: str | None, settings: Settings) -> tuple[int, str]:
    """Priorité: arg explicite > Settings.app.log_level > forcage DEBUG"""
    raw = (level or settings.app.log_level).upper()
    if raw not in _VALID_LEVELS:
        raise ValueError(f"Invalid log level: {raw!r}. Must be one of {_VALID_LEVELS}")
    if settings.app.debug and raw == "INFO" and level is None:
        raw = "DEBUG"
    return _LEVEL_NUMBERS[raw], raw


def _resolve_log_file(log_file: Path | None, settings: Settings) -> Path:
    """Défaut externalisé: {data_dir}/logs/f1_predict.log, jamais hardcodé"""
    target = log_file or (settings.app.data_dir / "logs" / "f1_predict.log")
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _drop_secret(
    logger: Any, method_name: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    """Drop secret values from logs."""
    for key in ("api_key", "password", "token", "secret"):
        if key in event_dict and event_dict[key] != "***":
            event_dict[key] = "***"
    return event_dict


def configure_logging(
    level: str | None = None,
    *,
    settings: Settings | None = None,
    log_file: Path | None = None,
    force: bool = False,
) -> None:
    """A appeler UNE fois au démarrage. Idempotent sauf force=True."""
    global _CONFIGURED
    if _CONFIGURED and not force:
        return
    if force:
        reset_logging()

    from f1_predict.config.settings import get_settings

    eff_settings = settings or get_settings()
    numeric_level, _ = _resolve_level(level, eff_settings)
    file_path = _resolve_log_file(log_file, eff_settings)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(logging.Formatter("%(message)s"))

    file_handler = logging.handlers.RotatingFileHandler(
        file_path,
        maxBytes=_DEFAULT_MAX_BYTES,
        backupCount=_DEFAULT_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setLevel(numeric_level)
    file_handler.setFormatter(logging.Formatter("%(message)s"))

    logging.basicConfig(
        handlers=[console_handler, file_handler],
        level=numeric_level,
        force=True,
    )
    logging.captureWarnings(True)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.add_log_level,
            structlog.stdlib.add_logger_name,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            _drop_secret,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )
    _CONFIGURED = True


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Get a logger with the given name, or the root logger if no name is provided."""
    return cast(structlog.stdlib.BoundLogger, structlog.get_logger(name or "f1_predict"))


def reset_logging() -> None:
    """Test only: Reset logging configuration to default state."""
    global _CONFIGURED
    _CONFIGURED = False
    root = logging.getLogger()
    for handler in root.handlers[:]:
        root.removeHandler(handler)
        with contextlib.suppress(Exception):
            handler.close()
    root.setLevel(logging.WARNING)
    structlog.reset_defaults()


def is_configured() -> bool:
    return _CONFIGURED
