"""Command-line interface for yubiprice (Phase 7)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from yubiprice import __version__


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``yubiprice`` CLI."""
    parser = argparse.ArgumentParser(
        prog="yubiprice",
        description="Deterministic, high-precision bond pricing engine.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.parse_args(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
