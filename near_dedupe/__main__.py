"""Entry point for ``python -m near_dedupe``."""
import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main() or 0)
