"""ARCH-003 — Tests de la configuration centralisée (YAML + ENV F1_*)."""

import json
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from f1_predict.__main__ import main
from f1_predict.config import Settings, get_settings, reload_settings, reset_logging
from f1_predict.config.settings import DataSettings


@pytest.fixture(autouse=True)
def _clean_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """Isole chaque test : pas de F1_* résiduel, CWD vide, cache et logging vidés."""
    for var in [v for v in os.environ if v.startswith("F1_")]:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    reset_logging()
    yield
    reset_logging()
    get_settings.cache_clear()


def test_defaults_sans_yaml_ni_env(tmp_path: Path) -> None:
    """Sans configs/ ni ENV : les defaults code doivent suffire (fail-safe CI)."""
    settings = Settings.from_yaml(tmp_path)

    assert settings.app.env == "dev"
    assert settings.app.log_level == "INFO"
    assert settings.api.port == 8000
    assert settings.ml.champion_model == "xgboost"
    assert settings.mlflow.registry_model_name == "f1-race-predictor"
    assert settings.mlflow.champion_alias == "champion"
    assert settings.llm.temperature == 0.2
    assert settings.llm.api_key is None


def test_env_override_gagne_sur_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Contrat ARCH-003 : ENV F1_* prioritaire sur YAML (prod/secrets)."""
    (tmp_path / "application.yaml").write_text('env: "dev"\nlog_level: "INFO"\n', encoding="utf-8")
    (tmp_path / "api.yaml").write_text("port: 8000\n", encoding="utf-8")
    monkeypatch.setenv("F1_APP__ENV", "prod")
    monkeypatch.setenv("F1_API__PORT", "9000")

    settings = Settings.from_yaml(tmp_path)

    assert settings.app.env == "prod"
    assert settings.api.port == 9000


def test_yaml_charge_toutes_sections(tmp_path: Path) -> None:
    """Détecte un renommage fichier/clé cassé (FILE_TO_KEY)."""
    (tmp_path / "application.yaml").write_text(
        'env: "test"\nlog_level: "DEBUG"\n', encoding="utf-8"
    )
    (tmp_path / "data.yaml").write_text(
        'raw_dir: "data/raw-test"\nseason: 2023\n', encoding="utf-8"
    )
    (tmp_path / "ml.yaml").write_text(
        'feature_version: "v9"\nwalk_forward_splits: 5\n', encoding="utf-8"
    )
    (tmp_path / "mlflow.yaml").write_text(
        'registry_model_name: "f1-race-predictor-test"\n', encoding="utf-8"
    )
    (tmp_path / "api.yaml").write_text("port: 9001\n", encoding="utf-8")
    (tmp_path / "llm.yaml").write_text(
        'model: "gpt-4o-mini-test"\ntemperature: 0.5\n', encoding="utf-8"
    )

    settings = Settings.from_yaml(tmp_path)

    assert settings.app.env == "test"
    assert settings.app.log_level == "DEBUG"
    assert settings.data.raw_dir == Path("data/raw-test")
    assert settings.data.season == 2023
    assert settings.ml.feature_version == "v9"
    assert settings.ml.walk_forward_splits == 5
    assert settings.mlflow.registry_model_name == "f1-race-predictor-test"
    assert settings.api.port == 9001
    assert settings.llm.model == "gpt-4o-mini-test"
    assert settings.llm.temperature == 0.5


def test_yaml_invalide_erreur_explicite(tmp_path: Path) -> None:
    """Un YAML cassé doit hurler au démarrage, pas produire une config à moitié vide."""
    (tmp_path / "application.yaml").write_text("{ invalide: [", encoding="utf-8")

    with pytest.raises(ValueError, match="YAML invalide"):
        Settings.from_yaml(tmp_path)


def test_secret_jamais_en_clair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Garde-fou 'jamais hardcodé' : SecretStr masqué dans repr et dump."""
    monkeypatch.setenv("F1_LLM__API_KEY", "sk-test-123")

    settings = Settings.from_yaml(tmp_path)

    assert isinstance(settings.llm.api_key, SecretStr)
    assert settings.llm.api_key is not None
    assert settings.llm.api_key.get_secret_value() == "sk-test-123"
    assert "sk-test-123" not in repr(settings.llm.api_key)
    assert "sk-test-123" not in str(settings.model_dump())


def test_get_settings_cache_et_reload() -> None:
    """Singleton prod (lru_cache) + rechargement explicite pour les tests."""
    first = get_settings()
    second = get_settings()
    assert first is second

    third = reload_settings()
    assert isinstance(third, Settings)
    assert third is not first
    assert get_settings() is third


def test_openf1_defaults(tmp_path: Path) -> None:
    """DATA-004 : valeurs initiales du bloc openf1 (mode dégradé, tier gratuit)."""
    settings = Settings.from_yaml(tmp_path)

    d = settings.data
    assert d.openf1_base_url == "https://api.openf1.org/v1"
    assert d.openf1_timeout_seconds == 30.0
    assert d.openf1_max_retries == 3
    assert d.openf1_retry_backoff_seconds == 1.0
    assert d.openf1_retry_backoff_max_seconds == 30.0
    assert d.openf1_rate_limit_rps == 2.5
    assert d.openf1_rate_limit_rpm == 25
    assert d.openf1_max_records == 200_000
    assert d.openf1_store_enabled is True
    assert d.openf1_cache_max_age_hours == 24.0
    assert d.openf1_live_enabled is False
    assert d.openf1_live_token is None


def test_openf1_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """DATA-004 : ENV gagne sur YAML, token jamais en clair dans repr/dump."""
    (tmp_path / "data.yaml").write_text(
        "openf1_max_retries: 5\nopenf1_live_token: from-yaml\n", encoding="utf-8"
    )
    monkeypatch.setenv("F1_DATA__OPENF1_MAX_RETRIES", "1")
    monkeypatch.setenv("F1_DATA__OPENF1_TIMEOUT_SECONDS", "7")
    monkeypatch.setenv("F1_DATA__OPENF1_LIVE_ENABLED", "true")
    monkeypatch.setenv("F1_DATA__OPENF1_LIVE_TOKEN", "sk-openf1-live-42")

    settings = Settings.from_yaml(tmp_path)

    assert settings.data.openf1_max_retries == 1
    assert settings.data.openf1_timeout_seconds == 7.0
    assert settings.data.openf1_live_enabled is True
    token = settings.data.openf1_live_token
    assert token is not None
    assert token.get_secret_value() == "sk-openf1-live-42"
    assert "sk-openf1-live-42" not in repr(settings.data)
    assert "sk-openf1-live-42" not in str(settings.model_dump())


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("openf1_timeout_seconds", 0.5),
        ("openf1_timeout_seconds", 121.0),
        ("openf1_max_retries", -1),
        ("openf1_max_retries", 11),
        ("openf1_rate_limit_rps", 0.01),
        ("openf1_rate_limit_rps", 11.0),
        ("openf1_rate_limit_rpm", 0),
        ("openf1_rate_limit_rpm", 61),
        ("openf1_max_records", 0),
        ("openf1_cache_max_age_hours", -1.0),
    ],
)
def test_openf1_bornes_rejectees(field: str, value: float | int) -> None:
    """DATA-004 : les capes pydantic refusent les valeurs absurdes."""
    with pytest.raises(ValidationError):
        DataSettings(**{field: value})


def test_main_log_startup_json(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    """Nouveau contrat ARCH-004 : main() logue 'startup' en JSON au niveau configure."""
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    (config_dir / "application.yaml").write_text(
        'env: "test"\nlog_level: "DEBUG"\n', encoding="utf-8"
    )

    main()

    out_lines = [line for line in capfd.readouterr().out.splitlines() if line.strip()]
    startup_log = None
    for line in out_lines:
        try:
            entry = json.loads(line)
            if entry.get("event") == "startup":
                startup_log = entry
                break
        except json.JSONDecodeError:
            continue
    assert startup_log is not None, "startup log not found"
    assert startup_log["event"] == "startup"
    assert startup_log["env"] == "test"
    assert startup_log["log_level"] == "DEBUG"
    assert startup_log["level"] == "info"
    assert (tmp_path / "data" / "logs" / "f1_predict.log").exists()
