import json

import pytest

from f1_predict.__main__ import main
from f1_predict.config import reset_logging


def test_main_runs(capfd: pytest.CaptureFixture[str]) -> None:
    """ARCH-004 : main() demarre sans erreur et logue 'startup' en JSON."""
    try:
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
    finally:
        reset_logging()
