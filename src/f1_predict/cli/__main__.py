#!/usr/bin/env python
"""Entry point for python -m f1_predict.cli"""

from f1_predict.cli import main

if __name__ == "__main__":
    import sys

    sys.exit(main())
