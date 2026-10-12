"""ARCH-004 — Tests du logging centralisé (structlog JSON, console + fichier)."""

import json
import logging
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from f1_predict.config import configure_logging, get_logger, get_settings, reset_logging
from f1_predict.config.logging import is_configured
from f1_predict.config.settings import AppSettings, Settings


@pytest.fixture()
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Isole chaque test : pas de F1_* résiduel, CWD vide, logging + cache vidés."""
    for var in [v for v in os.environ if v.startswith("F1_")]:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    reset_logging()
    yield tmp_path
    reset_logging()
    get_settings.cache_clear()


def _make_settings(tmp_path: Path, **app_kwargs: Any) -> Settings:
    """Settings explicites (pas de YAML) avec data_dir isolé dans tmp_path."""
    return Settings(app=AppSettings(data_dir=tmp_path / "data", **app_kwargs))


def _read_json_lines(log_file: Path) -> list[dict[str, Any]]:
    lines = [line for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [json.loads(line) for line in lines]


def test_configure_idempotent_sans_dupliquer_handlers(_isolated: Path) -> None:
    """Deux appels sans force ne doivent pas dupliquer les handlers (lignes en double)."""
    settings = _make_settings(_isolated)

    configure_logging(settings=settings)
    configure_logging(settings=settings)

    assert is_configured()
    assert len(logging.getLogger().handlers) == 2


def test_force_reconfigure_change_niveau(_isolated: Path) -> None:
    """force=True reconfigure vraiment (sinon le 2e appel serait no-op)."""
    configure_logging(settings=_make_settings(_isolated, log_level="INFO"))
    assert logging.getLogger().level == logging.INFO

    configure_logging(settings=_make_settings(_isolated, log_level="DEBUG"), force=True)

    assert logging.getLogger().level == logging.DEBUG
    assert len(logging.getLogger().handlers) == 2


def test_niveau_invalide_leve_valueerror(_isolated: Path) -> None:
    """Un niveau inconnu doit hurler au démarrage, pas logger en silence."""
    with pytest.raises(ValueError, match="Invalid log level"):
        configure_logging(level="VERBOSE", settings=_make_settings(_isolated))


def test_debug_force_niveau_si_defaut(_isolated: Path) -> None:
    """debug=True fait descendre INFO (défaut) vers DEBUG, mais respecte un niveau durci."""
    configure_logging(settings=_make_settings(_isolated, debug=True))
    assert logging.getLogger().level == logging.DEBUG

    configure_logging(
        settings=_make_settings(_isolated, debug=True, log_level="WARNING"), force=True
    )
    assert logging.getLogger().level == logging.WARNING


def test_json_fichier_et_console_contiennent_champs(
    _isolated: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """Fichier ET console contiennent du JSON pur avec level/event/logger/timestamp."""
    log_file = _isolated / "custom.log"
    configure_logging(settings=_make_settings(_isolated), log_file=log_file)

    get_logger("test-json").info("hello", race="singapore")

    file_events = _read_json_lines(log_file)
    assert len(file_events) == 1
    entry = file_events[0]
    assert entry["event"] == "hello"
    assert entry["race"] == "singapore"
    assert entry["level"] == "info"
    assert entry["logger"] == "test-json"
    assert entry["timestamp"].endswith("Z")

    out_lines = [line for line in capfd.readouterr().out.splitlines() if line.strip()]
    console_entry = json.loads(out_lines[-1])
    assert console_entry["event"] == "hello"
    assert console_entry["level"] == "info"


def test_secret_masque(_isolated: Path) -> None:
    """api_key/password/token ne doivent jamais apparaître en clair dans les logs."""
    log_file = _isolated / "secret.log"
    configure_logging(settings=_make_settings(_isolated), log_file=log_file)

    get_logger("test-secret").info("login", api_key="sk-123", password="hunter2", user="enzo")

    raw = log_file.read_text(encoding="utf-8")
    assert "sk-123" not in raw
    assert "hunter2" not in raw
    entry = _read_json_lines(log_file)[0]
    assert entry["api_key"] == "***"
    assert entry["password"] == "***"
    assert entry["user"] == "enzo"


def test_log_file_parent_cree_et_defaut_data_dir(_isolated: Path) -> None:
    """Sans log_file explicite : {data_dir}/logs/f1_predict.log, dossier auto-créé."""
    configure_logging(settings=_make_settings(_isolated))

    expected = _isolated / "data" / "logs" / "f1_predict.log"
    assert expected.exists()

    get_logger("test-path").info("ping")
    assert len(_read_json_lines(expected)) == 1


def test_configure_depuis_env(_isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Sans settings explicite : le niveau vient de F1_APP__LOG_LEVEL (prod/secrets)."""
    monkeypatch.setenv("F1_APP__LOG_LEVEL", "WARNING")

    configure_logging()

    assert logging.getLogger().level == logging.WARNING
