"""runs.jsonl: one line per training run and per evaluation, so nothing is tried twice by accident."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

LEDGER = "runs.jsonl"


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def append(runs_dir: Path, entry: dict) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / LEDGER
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"at": now(), **entry}, ensure_ascii=False) + "\n")
    return path


def read(runs_dir: Path) -> list[dict]:
    path = runs_dir / LEDGER
    if not path.is_file():
        return []
    entries, broken = [], 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:  # e.g. a line cut short when a process was killed
                broken += 1
    if broken:
        print(f"WARNING: skipped {broken} unreadable line(s) in {path}", file=sys.stderr)
    return entries


def table(entries: list[dict]) -> list[str]:
    """Plain-text summary: each adapter with its settings and every score recorded for it."""
    trains = [e for e in entries if e.get("kind") == "train"]
    evals = [e for e in entries if e.get("kind") == "eval"]
    lines: list[str] = []

    if trains:
        lines.append("Training runs")
        for run in trains:
            scores = [e for e in evals if e.get("model") == run.get("name")]
            lines.append(
                f"  {run.get('name')}  base {run.get('base_model')}  rows {run.get('rows')}  "
                f"epochs {run.get('epochs')}  rank {run.get('rank')}  prompt {run.get('prompt_fingerprint') or '-'}"
            )
            if not scores:
                lines.append("      no evaluation recorded: an adapter without a score is not a result")
            for score in scores:
                lines.append("      " + _score_line(score))

    other = [e for e in evals if e.get("model") not in {t.get("name") for t in trains}]
    if other:
        lines.append("Other evaluations (baselines)")
        for score in other:
            lines.append(f"  {score.get('model')}  " + _score_line(score))

    prints = {t.get("prompt_fingerprint") for t in trains if t.get("prompt_fingerprint")}
    if len(prints) > 1:
        lines.append("")
        lines.append(
            f"Note: these runs were trained against {len(prints)} different prompts "
            f"({', '.join(sorted(prints))}); their scores are not comparable with each other."
        )
    eval_sets = {e.get("eval_sha256") for e in evals if e.get("eval_sha256")}
    if len(eval_sets) > 1:
        lines.append("")
        lines.append(
            f"Note: {len(eval_sets)} different eval files were used; compare only scores from the same file."
        )
    return lines or ["No runs recorded yet."]


def _score_line(score: dict) -> str:
    accuracy = score.get("accuracy")
    shown = "-" if accuracy is None else f"{accuracy:.1%}"
    return (
        f"{shown}  ({score.get('correct')}/{score.get('scored')})  on {score.get('eval_file')}  "
        f"[{(score.get('eval_sha256') or '')[:8]}]  {score.get('at', '')}"
    )
