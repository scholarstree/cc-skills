# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Score a model or adapter on a held-out set, or compare two earlier scores row by row.

The model is reached through any OpenAI-compatible chat endpoint (vLLM, llama.cpp server,
Ollama, LM Studio), so the same command scores the base model, a larger model and an
adapter, and the numbers are comparable. Answers are scored by exact match, as JSON when
the label is JSON. No judge model is involved, so re-running gives the same score.

  score:    uv run eval_adapter.py --model my-adapter --eval eval.jsonl
  compare:  uv run eval_adapter.py --compare before/results.json after/results.json

Exit codes: 0 ok, 1 failed (endpoint unreachable, or every request errored), 2 bad arguments.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lorakit import EXIT_BAD_ARGS, EXIT_FAILED, EXIT_OK, utf8_stdio  # noqa: E402
from lorakit import data, ledger, score  # noqa: E402


def ask(endpoint: str, api_key: str | None, model: str, messages: list[dict], max_tokens: int,
        temperature: float, timeout: float, extra: dict) -> str:
    body = {"model": model, "messages": messages, "max_tokens": max_tokens,
            "temperature": temperature, **extra}
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        endpoint.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return payload["choices"][0]["message"].get("content") or ""


def run_eval(args) -> int:
    if not args.model or not args.evaluation:
        print("FAILED: --model and --eval are required (or use --compare A B)")
        return EXIT_BAD_ARGS
    if not args.evaluation.is_file():
        print(f"FAILED: no such file: {args.evaluation}")
        return EXIT_BAD_ARGS
    try:
        extra = json.loads(args.extra_body) if args.extra_body else {}
    except json.JSONDecodeError:
        print("FAILED: --extra-body is not valid JSON")
        return EXIT_BAD_ARGS

    try:
        rows = data.load_rows(args.evaluation)
    except ValueError as exc:
        print(f"FAILED: {exc}")
        return EXIT_FAILED
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        print(f"FAILED: {args.evaluation.name} has no rows")
        return EXIT_FAILED
    repeated = score.repeated_ids([{"id": row.id} for row in rows])
    if repeated:
        # Rows are matched by id in --compare; a repeated id would merge two rows.
        print(f"FAILED: {len(repeated)} row id(s) appear more than once in {args.evaluation.name}, e.g. {repeated[0]}. "
              "Remove the duplicate rows or give each row a unique 'id'")
        return EXIT_FAILED
    if args.match == "json":
        bad = [row.line for row in rows if not score.parses_as_json(row.answer)]
        if bad:
            print(f"FAILED: --match json, but {len(bad)} label(s) are not valid JSON, first at line {bad[0]}")
            return EXIT_BAD_ARGS

    # The key is sent only when the user names the variable that holds it, so a key kept in the
    # environment for another service never goes to an endpoint it was not meant for.
    api_key = None
    if args.api_key_env:
        api_key = os.environ.get(args.api_key_env)
        if not api_key:
            print(f"FAILED: --api-key-env {args.api_key_env}, but that environment variable is empty or not set")
            return EXIT_BAD_ARGS

    def one(row: data.Row) -> dict:
        started = time.monotonic()
        result = {"id": row.id, "category": row.category, "user": row.user,
                  "expected": row.answer, "got": None, "correct": False, "error": None, "seconds": None}
        try:
            got = ask(args.endpoint, api_key, args.model, row.prompt_messages, args.max_tokens,
                      args.temperature, args.timeout, extra)
            result["got"] = got
            result["seconds"] = round(time.monotonic() - started, 3)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:200]
            result["error"] = f"HTTP {exc.code}: {detail}"
            return result
        except Exception as exc:  # a timeout or a malformed reply is a failed row, not a wrong answer
            result["error"] = f"{type(exc).__name__}: {exc}"
            return result
        # Outside the try: a scoring problem is a bug to surface, not a failed request.
        result["correct"] = score.matches(row.answer, got, args.match, args.unordered_lists)
        return result

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        results = list(pool.map(one, rows))

    summary = score.summarise(results)
    out_dir = _new_results_dir(args)
    if out_dir is None:
        print(f"FAILED: {args.out / 'results.json'} already exists; earlier results are never overwritten")
        return EXIT_BAD_ARGS
    out_file = out_dir / "results.json"
    eval_sha = data.sha256_file(args.evaluation)
    out_file.write_text(json.dumps({
        "model": args.model, "endpoint": args.endpoint, "eval_file": args.evaluation.name,
        "eval_sha256": eval_sha, "match": args.match, "temperature": args.temperature,
        "summary": summary, "rows": results,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if summary["scored"] == 0:
        first = next((r["error"] for r in results if r["error"]), "no rows")
        print(f"FAILED: no request succeeded. First error: {first}")
        return EXIT_FAILED

    ledger.append(args.runs_dir, {
        "kind": "eval", "model": args.model, "eval_file": args.evaluation.name, "eval_sha256": eval_sha,
        "accuracy": summary["accuracy"], "correct": summary["correct"], "scored": summary["scored"],
        "errors": summary["errors"], "results": str(out_file),
    })

    print(f"{args.model} on {args.evaluation.name}: "
          f"{summary['accuracy']:.1%}  ({summary['correct']}/{summary['scored']})")
    if summary["errors"]:
        print(f"  {summary['errors']} request(s) failed and are not counted; see 'error' in the results file")
    for name, part in summary["by_category"].items():
        if name != "(none)" or len(summary["by_category"]) > 1:
            print(f"  {name:<24} {part['accuracy']:>6.1%}  ({part['correct']}/{part['rows']})")
    if summary["seconds_p50"] is not None:
        print(f"  seconds per answer: median {summary['seconds_p50']}, 95th percentile {summary['seconds_p95']}")
    print(f"RESULTS_FILE: {out_file}")
    return EXIT_OK


def run_compare(before_path: Path, after_path: Path, show: int) -> int:
    for path in (before_path, after_path):
        if not path.is_file():
            print(f"FAILED: no such file: {path}")
            return EXIT_BAD_ARGS
    before = json.loads(before_path.read_text(encoding="utf-8"))
    after = json.loads(after_path.read_text(encoding="utf-8"))
    if before.get("eval_sha256") != after.get("eval_sha256"):
        print("WARNING: the two runs used different eval files; only rows with the same id are compared")
    try:
        diff = score.compare(before, after)
    except ValueError as exc:
        print(f"FAILED: {exc}")
        return EXIT_FAILED
    n = diff["shared_rows"]
    if n == 0:
        print("FAILED: the two result files share no rows")
        return EXIT_FAILED

    print(f"before: {before.get('model')}  {diff['correct_before']}/{n}  ({diff['correct_before'] / n:.1%})")
    print(f"after:  {after.get('model')}  {diff['correct_after']}/{n}  ({diff['correct_after'] / n:.1%})")
    print(f"fixed {len(diff['fixed'])}, regressed {len(diff['regressed'])}, "
          f"net {len(diff['fixed']) - len(diff['regressed']):+d}")
    for name, part in diff["by_category"].items():
        print(f"  {name:<24} fixed {part['fixed']}, regressed {part['regressed']}")
    p = diff["p_value"]
    shown = "< 0.0001" if p < 0.0001 else f"= {p}"
    if p < 0.05:
        print(f"sign test on the changed rows: p {shown} (unlikely to be chance)")
    else:
        print(f"sign test on the changed rows: p {shown} (this difference could be chance; do not report it as a win)")

    # The wrong answer is the informative one: the new answer for a regression, the old one for a fix.
    wrong = {"Regressed": {row["id"]: row for row in after["rows"]},
             "Fixed": {row["id"]: row for row in before["rows"]}}
    for label, ids in (("Regressed", diff["regressed"]), ("Fixed", diff["fixed"])):
        if ids and show:
            print(f"{label} (first {min(show, len(ids))}):")
            for row_id in ids[:show]:
                row = wrong[label][row_id]
                print(f"  [{row_id}] {_one_line(row['user'])}")
                when = "wrong now" if label == "Regressed" else "wrong before"
                print(f"      {'expected':<13}{_one_line(row['expected'])}")
                print(f"      {when:<13}{_one_line(row['got'] or '')}")
    return EXIT_OK


def _one_line(text: str, width: int = 110) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[:width - 3] + "..."


def _new_results_dir(args) -> Path | None:
    """A folder no earlier run has used, so a later (even failed) run never replaces a result."""
    if args.out:
        if (args.out / "results.json").exists():
            return None
        args.out.mkdir(parents=True, exist_ok=True)
        return args.out
    stem = args.runs_dir / "evals" / f"{_safe(args.model)}-{time.strftime('%Y%m%d-%H%M%S')}"
    stem.parent.mkdir(parents=True, exist_ok=True)
    for n in range(1, 1000):
        candidate = stem if n == 1 else stem.with_name(f"{stem.name}-{n}")
        try:
            candidate.mkdir()  # atomic: two runs started together get different folders
            return candidate
        except FileExistsError:
            continue
    raise RuntimeError(f"could not find a free results folder next to {stem}")


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in name)


def main() -> int:
    utf8_stdio()
    parser = argparse.ArgumentParser(description="Score a model or adapter, or compare two scores.")
    parser.add_argument("--model", help="model or adapter name as the endpoint lists it")
    parser.add_argument("--eval", type=Path, dest="evaluation", help="held-out set (chat-format JSONL)")
    parser.add_argument("--endpoint", default="http://localhost:8000/v1", help="OpenAI-compatible base URL")
    parser.add_argument("--api-key-env", default=None, metavar="VAR",
                        help="environment variable holding the API key, if the endpoint needs one "
                             "(no key is sent unless this is given)")
    parser.add_argument("--match", choices=["auto", "json", "text"], default="auto")
    parser.add_argument("--unordered-lists", action="store_true",
                        help="treat JSON lists as sets (order does not matter)")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=120.0, help="seconds per request")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int, help="score only the first N rows")
    parser.add_argument("--extra-body", help="JSON merged into each request, for server-specific options")
    parser.add_argument("--runs-dir", type=Path, default=Path("lora-runs"))
    parser.add_argument("--out", type=Path, help="folder for results.json (default: under --runs-dir)")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("BEFORE", "AFTER"),
                        help="compare two results.json files instead of scoring")
    parser.add_argument("--show", type=int, default=5, help="changed rows to print per group with --compare")
    args = parser.parse_args()

    if args.compare:
        return run_compare(args.compare[0], args.compare[1], args.show)
    try:
        return run_eval(args)
    except ValueError as exc:
        print(f"FAILED: {exc}")
        return EXIT_BAD_ARGS


if __name__ == "__main__":
    sys.exit(main())
