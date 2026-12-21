# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Check a chat-format JSONL dataset before any GPU time is spent on it.

Finds what makes a fine-tune fail quietly: malformed rows, one prompt with two labels,
eval questions that are also in the training set, a system prompt that never varies, one
label dominating. On success it writes <dataset>.meta.json, which train_lora.py reads to
refuse a dataset that was edited afterwards or built from a prompt that has since changed.

Exit codes: 0 ok (warnings allowed), 1 errors found, 2 bad arguments.
Run with uv:  uv run check_dataset.py train.jsonl --eval eval.jsonl --prompt-file prompt.txt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lorakit import EXIT_BAD_ARGS, EXIT_FAILED, EXIT_OK, utf8_stdio  # noqa: E402
from lorakit import data, ledger  # noqa: E402


def main() -> int:
    utf8_stdio()
    parser = argparse.ArgumentParser(description="Check a fine-tuning dataset (chat-format JSONL).")
    parser.add_argument("train", type=Path, help="training set, one JSON object per line")
    parser.add_argument("--eval", type=Path, dest="evaluation", help="held-out set to check for leakage")
    parser.add_argument("--prompt-file", type=Path, action="append", default=[],
                        help="template the system prompt is rendered from (repeatable)")
    parser.add_argument("--prompt-key", action="append", default=[], metavar="NAME=VALUE",
                        help="a setting that changes how the prompt renders (repeatable)")
    parser.add_argument("--json-output", action="store_true", help="every label must be valid JSON")
    parser.add_argument("--json", action="store_true", dest="as_json", help="print the report as JSON")
    args = parser.parse_args()

    for path in [args.train, args.evaluation, *args.prompt_file]:
        if path is not None and not path.is_file():
            print(f"FAILED: no such file: {path}")
            return EXIT_BAD_ARGS

    report = data.Report()
    train = data.load_rows(args.train, report)
    data.check_rows(train, report, json_output=args.json_output)
    if args.evaluation:
        evaluation = data.load_rows(args.evaluation, report)
        repeated = (report.stats.get("repeated_ids") or {}).get(str(args.evaluation))
        if repeated:
            report.error(f"{repeated} row id(s) appear more than once in the eval set; rows are compared by id, "
                         "so remove the duplicate rows or give each row a unique 'id'")
        if args.json_output:
            bad = [row.line for row in evaluation if not data._parses_as_json(row.answer)]
            if bad:
                report.error(f"{len(bad)} eval label(s) are not valid JSON, first at line {bad[0]}")
        data.check_leakage(train, evaluation, report)

    fingerprint = data.prompt_fingerprint(args.prompt_file, args.prompt_key)
    if fingerprint is None:
        report.warn(
            "no --prompt-file given, so a later prompt edit cannot be detected. "
            "Pass the file(s) the system prompt is rendered from"
        )
    report.stats["prompt_fingerprint"] = fingerprint

    meta = None
    if not report.errors:
        meta = data.write_meta(args.train, report, fingerprint, args.prompt_file, args.prompt_key, ledger.now())

    if args.as_json:
        print(json.dumps({"ok": not report.errors, "errors": report.errors, "warnings": report.warnings,
                          "stats": report.stats, "meta": str(meta) if meta else None}, indent=2))
    else:
        _print(report, args, meta)
    return EXIT_FAILED if report.errors else EXIT_OK


def _print(report: data.Report, args, meta: Path | None) -> None:
    stats = report.stats
    print(f"{args.train.name}: {stats.get('rows', 0)} rows")
    if "distinct_system_prompts" in stats:
        print(f"  distinct system prompts   {stats['distinct_system_prompts']}")
        print(f"  distinct labels           {stats['distinct_labels']} (most common is {stats['top_label_share']:.1%} of rows)")
        print(f"  exact duplicate rows      {stats['exact_duplicates']}")
        print(f"  label share of characters {stats['label_share_of_characters']:.1%}")
    for name, count in (stats.get("categories") or {}).items():
        print(f"  category {name}: {count}")
    if "eval_rows" in stats:
        near = stats.get("eval_near_duplicates")
        print(f"{args.evaluation.name}: {stats['eval_rows']} rows, "
              f"{stats['eval_exact_overlap']} also in training, "
              f"{'not checked' if near is None else near} near-duplicates")
    print(f"prompt fingerprint: {stats.get('prompt_fingerprint') or 'none'}")
    for message in report.warnings:
        print(f"WARNING: {message}")
    for message in report.errors[:20]:
        print(f"ERROR: {message}")
    if len(report.errors) > 20:
        print(f"ERROR: ... and {len(report.errors) - 20} more")
    if report.errors:
        print("FAILED: fix the errors above; nothing was written")
    else:
        print(f"OK: wrote {meta}")


if __name__ == "__main__":
    sys.exit(main())
