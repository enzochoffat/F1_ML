import json

import pytest

from f1_predict.__main__ import main
from f1_predict.config import reset_logging


def test_main_runs(capfd: pytest.CaptureFixture[str]) -> None:
    """ARCH-004 : main() démarre sans erreur et logue 'startup' en JSON."""
    try:
        main()
        out_lines = [line for line in capfd.readouterr().out.splitlines() if line.strip()]
        entry = json.loads(out_lines[-1])
        assert entry["event"] == "startup"
    finally:
        reset_logging()
