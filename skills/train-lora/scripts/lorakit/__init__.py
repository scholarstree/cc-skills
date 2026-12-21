"""lorakit: the shared pieces of the train-lora skill. Standard library only."""
from __future__ import annotations

import sys

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_BAD_ARGS = 2
EXIT_STALE = 4


def utf8_stdio() -> None:
    """Non-ASCII text on Windows consoles and pipes."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
