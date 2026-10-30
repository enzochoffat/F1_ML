#!/usr/bin/env python
"""CLI principal pour F1 PredictAI."""

from __future__ import annotations

import sys

from f1_predict.cli.commands import build_dataset_main, predict_next_race_main
from f1_predict.config.logging import configure_logging

configure_logging()


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python -m f1_predict.cli <command> [args...]")
        print("Commands: build-dataset, predict-next-race")
        return 1

    cmd = sys.argv[1]
    args = sys.argv[2:]

    if cmd == "build-dataset":
        return build_dataset_main(args)
    elif cmd == "predict-next-race":
        return predict_next_race_main(args)
    else:
        print(f"Unknown command: {cmd}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
