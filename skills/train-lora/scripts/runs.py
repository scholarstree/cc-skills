# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Show what has been tried: every training run with its settings and every score recorded for it.

Run with uv:  uv run runs.py [--runs-dir lora-runs] [--json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lorakit import EXIT_OK, utf8_stdio  # noqa: E402
from lorakit import ledger  # noqa: E402


def main() -> int:
    utf8_stdio()
    parser = argparse.ArgumentParser(description="List recorded training runs and evaluations.")
    parser.add_argument("--runs-dir", type=Path, default=Path("lora-runs"))
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    entries = ledger.read(args.runs_dir)
    if args.as_json:
        print(json.dumps(entries, indent=2, ensure_ascii=False))
    else:
        print("\n".join(ledger.table(entries)))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
