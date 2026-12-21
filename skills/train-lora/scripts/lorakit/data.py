"""Chat-format JSONL datasets: loading, validation, hashing and the prompt fingerprint.

A row is one JSON object per line:

    {"messages": [{"role": "system", "content": "..."},
                  {"role": "user", "content": "..."},
                  {"role": "assistant", "content": "..."}],
     "category": "optional label", "id": "optional stable id"}

The last message must be the assistant's; it is the label.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

ROLES = ("system", "user", "assistant")
NEAR_DUPLICATE = 0.9          # token-set Jaccard at or above this counts as a near-duplicate
MAX_NEAR_PAIRS = 4_000_000    # skip the near-duplicate pass beyond this many comparisons


@dataclass
class Row:
    line: int
    messages: list[dict]
    category: str
    id: str

    @property
    def system(self) -> str:
        return "\n".join(m["content"] for m in self.messages if m["role"] == "system")

    @property
    def user(self) -> str:
        return "\n".join(m["content"] for m in self.messages[:-1] if m["role"] == "user")

    @property
    def answer(self) -> str:
        return self.messages[-1]["content"]

    @property
    def prompt_messages(self) -> list[dict]:
        return self.messages[:-1]


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def error(self, message: str) -> None:
        self.errors.append(message)

    def warn(self, message: str) -> None:
        self.warnings.append(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def row_id(system: str, user: str) -> str:
    return hashlib.sha1(f"{system}\x00{user}".encode("utf-8")).hexdigest()[:12]


def prompt_fingerprint(prompt_files: list[Path], keys: list[str] | None = None) -> str | None:
    """Hash of everything that decides what the system prompt says at run time.

    `prompt_files` are the template files the prompt is rendered from, `keys` any
    `name=value` settings that change the rendering. Line endings are normalised, so the
    same template gives the same fingerprint on Windows and Linux. None when nothing is
    declared.
    """
    if not prompt_files and not keys:
        return None
    digest = hashlib.sha256()
    for path in sorted(prompt_files, key=lambda p: p.name):
        text = Path(path).read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
        digest.update(path.name.encode("utf-8") + b"\x00" + text.encode("utf-8") + b"\x00")
    for key in sorted(keys or []):
        digest.update(b"key\x00" + key.encode("utf-8") + b"\x00")
    return digest.hexdigest()[:16]


def load_rows(path: Path, report: Report | None = None) -> list[Row]:
    """Read a dataset. Problems go to `report` when given, otherwise the first one raises."""
    rows: list[Row] = []
    seen_ids: Counter = Counter()

    def problem(line_no: int, message: str) -> None:
        text = f"{path.name}:{line_no}: {message}"
        if report is None:
            raise ValueError(text)
        report.error(text)

    # utf-8-sig: Notepad and PowerShell start UTF-8 files with a byte-order mark.
    with open(path, encoding="utf-8-sig") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                problem(line_no, f"not valid JSON ({exc.msg})")
                continue
            messages = obj.get("messages") if isinstance(obj, dict) else None
            if not isinstance(messages, list) or len(messages) < 2:
                problem(line_no, "needs a 'messages' list with at least a user and an assistant message")
                continue
            bad = next(
                (m for m in messages
                 if not isinstance(m, dict) or m.get("role") not in ROLES
                 or not isinstance(m.get("content"), str)),
                None,
            )
            if bad is not None:
                problem(line_no, "every message needs a role (system, user, assistant) and string content")
                continue
            if messages[-1]["role"] != "assistant":
                problem(line_no, "the last message must be the assistant's (it is the label)")
                continue
            if not any(m["role"] == "user" for m in messages[:-1]):
                problem(line_no, "no user message before the label")
                continue
            if not messages[-1]["content"].strip():
                problem(line_no, "the assistant message is empty")
                continue
            row = Row(line=line_no, messages=messages, category=str(obj.get("category") or ""), id="")
            row.id = str(obj.get("id") or row_id(row.system, row.user))
            seen_ids[row.id] += 1
            rows.append(row)
    repeated = sum(1 for count in seen_ids.values() if count > 1)
    if repeated and report is not None:
        report.stats.setdefault("repeated_ids", {})[str(path)] = repeated
    return rows


_WORD = re.compile(r"[^\W_]+")  # letters and digits in any script, not only ASCII


def _tokens(text: str) -> frozenset[str]:
    return frozenset(_WORD.findall(text.lower()))


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def check_rows(rows: list[Row], report: Report, json_output: bool = False) -> None:
    """Checks on one dataset: label format, duplicates, conflicts, variety and balance."""
    n = len(rows)
    report.stats["rows"] = n
    if n == 0:
        report.error("the dataset has no usable rows")
        return

    if json_output:
        bad = [row.line for row in rows if not _parses_as_json(row.answer)]
        if bad:
            report.error(
                f"{len(bad)} label(s) are not valid JSON (--json-output), first at line {bad[0]}"
            )

    by_prompt: dict[tuple[str, str], set[str]] = {}
    exact: Counter = Counter()
    for row in rows:
        by_prompt.setdefault((row.system, row.user), set()).add(row.answer)
        exact[(row.system, row.user, row.answer)] += 1
    conflicts = sum(1 for answers in by_prompt.values() if len(answers) > 1)
    if conflicts:
        report.error(f"{conflicts} prompt(s) appear with two different labels; the model cannot fit both")
    duplicates = sum(count - 1 for count in exact.values() if count > 1)
    report.stats["exact_duplicates"] = duplicates
    if duplicates > 0.05 * n:
        report.warn(f"{duplicates} exact duplicate rows ({duplicates / n:.0%}); they add weight, not information")

    systems = {row.system for row in rows}
    report.stats["distinct_system_prompts"] = len(systems)
    if len(systems) == 1 and n >= 50:
        report.warn(
            "every row has the same system prompt. If the prompt varies at run time "
            "(a catalogue, a schema, a list of names), vary it per row, or the adapter learns one prompt by heart"
        )

    answers = Counter(row.answer for row in rows)
    top_answer, top_count = answers.most_common(1)[0]
    report.stats["distinct_labels"] = len(answers)
    report.stats["top_label_share"] = round(top_count / n, 3)
    if top_count / n > 0.4 and n >= 50:
        shown = top_answer if len(top_answer) <= 60 else top_answer[:57] + "..."
        report.warn(f"one label is {top_count / n:.0%} of the rows: {shown}")

    categories = Counter(row.category for row in rows if row.category)
    if categories:
        report.stats["categories"] = dict(sorted(categories.items()))
        thin = [name for name, count in categories.items() if count < 5]
        if thin:
            report.warn(f"categories with fewer than 5 rows: {', '.join(sorted(thin))}")

    prompt_chars = sum(len(m["content"]) for row in rows for m in row.prompt_messages)
    answer_chars = sum(len(row.answer) for row in rows)
    report.stats["label_share_of_characters"] = round(answer_chars / max(1, prompt_chars + answer_chars), 4)


def check_leakage(train: list[Row], evaluation: list[Row], report: Report) -> None:
    """An eval row the model saw in training measures memory, not skill."""
    train_users = {row.user.strip().lower() for row in train}
    exact = [row for row in evaluation if row.user.strip().lower() in train_users]
    report.stats["eval_rows"] = len(evaluation)
    report.stats["eval_exact_overlap"] = len(exact)
    if exact:
        report.error(
            f"{len(exact)} eval question(s) also appear in the training set, first at eval line {exact[0].line}"
        )

    pairs = len(train) * len(evaluation)
    if pairs > MAX_NEAR_PAIRS:
        report.stats["eval_near_duplicates"] = None
        report.warn(f"near-duplicate check skipped ({pairs:,} comparisons); run it on a sample")
        return
    train_tokens = [_tokens(row.user) for row in train]
    near = 0
    for row in evaluation:
        if row.user.strip().lower() in train_users:
            continue
        tokens = _tokens(row.user)
        if any(_jaccard(tokens, other) >= NEAR_DUPLICATE for other in train_tokens):
            near += 1
    report.stats["eval_near_duplicates"] = near
    if near > 0.1 * max(1, len(evaluation)):
        report.warn(
            f"{near} eval question(s) ({near / len(evaluation):.0%}) are near-duplicates of training questions; "
            "the score will flatter the adapter"
        )


def _parses_as_json(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except (json.JSONDecodeError, TypeError):
        return False


def meta_path(dataset: Path) -> Path:
    return dataset.with_name(dataset.name + ".meta.json")


def write_meta(dataset: Path, report: Report, fingerprint: str | None, prompt_files: list[Path],
               keys: list[str], created: str) -> Path:
    meta = {
        "dataset": dataset.name,
        "dataset_sha256": sha256_file(dataset),
        "rows": report.stats.get("rows", 0),
        "prompt_fingerprint": fingerprint,
        "prompt_files": [p.name for p in prompt_files],
        "prompt_keys": sorted(keys),
        "checked_at": created,
        "stats": report.stats,
    }
    path = meta_path(dataset)
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def read_meta(dataset: Path) -> dict | None:
    path = meta_path(dataset)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def staleness(dataset: Path, prompt_files: list[Path], keys: list[str]) -> list[str]:
    """Reasons the dataset may no longer match what will be served. Empty means it is current."""
    meta = read_meta(dataset)
    if meta is None:
        return [f"{dataset.name} has not been checked: run check_dataset.py on it first"]
    reasons = []
    if meta.get("dataset_sha256") != sha256_file(dataset):
        reasons.append(f"{dataset.name} changed after it was checked: run check_dataset.py again")
    recorded = meta.get("prompt_fingerprint")
    current = prompt_fingerprint(prompt_files, keys)
    if recorded and current and recorded != current:
        reasons.append(
            f"the prompt changed since the dataset was built (fingerprint {recorded} then, {current} now): "
            "regenerate the dataset from the current prompt"
        )
    elif recorded and not current:
        reasons.append(
            "the dataset was checked with --prompt-file but none was given now, so the prompt cannot be compared"
        )
    elif current and not recorded:
        reasons.append(
            "the dataset was checked without --prompt-file, so it cannot be matched to the prompt given now: "
            "run check_dataset.py again with the same --prompt-file"
        )
    return reasons
