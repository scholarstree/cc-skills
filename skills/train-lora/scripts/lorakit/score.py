"""Scoring without a judge: exact answers, compared as JSON when both sides are JSON."""
from __future__ import annotations

import json
import re
from math import comb

_FENCE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*\n(.*?)\n?\s*```\s*$", re.DOTALL)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def clean(text: str) -> str:
    """Drop a reasoning block and a surrounding code fence; a model adds these around the answer."""
    text = _THINK.sub("", text or "").strip()
    fenced = _FENCE.match(text)
    return fenced.group(1).strip() if fenced else text


def _parse(text: str):
    try:
        return True, json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return False, None


def _canonical(value, unordered_lists: bool):
    if isinstance(value, dict):
        return {key: _canonical(item, unordered_lists) for key, item in sorted(value.items())}
    if isinstance(value, list):
        items = [_canonical(item, unordered_lists) for item in value]
        if unordered_lists:
            items.sort(key=lambda item: json.dumps(item, sort_keys=True, ensure_ascii=False))
        return items
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def matches(expected: str, got: str, mode: str = "auto", unordered_lists: bool = False) -> bool:
    """`mode`: text (trimmed strings), json (both must parse), auto (json when the label parses)."""
    got = clean(got)
    expected = expected.strip()
    if mode == "text":
        return expected == got
    ok_expected, value_expected = _parse(expected)
    if not ok_expected:
        if mode == "json":
            raise ValueError("--match json, but a label is not valid JSON")
        return expected == got
    ok_got, value_got = _parse(got)
    if not ok_got:
        return False
    return _canonical(value_expected, unordered_lists) == _canonical(value_got, unordered_lists)


def summarise(rows: list[dict]) -> dict:
    """`rows` carry correct (bool), error (str or None) and category."""
    scored = [row for row in rows if not row.get("error")]
    correct = sum(1 for row in scored if row["correct"])
    by_category: dict[str, list[int]] = {}
    for row in scored:
        bucket = by_category.setdefault(row.get("category") or "(none)", [0, 0])
        bucket[0] += int(row["correct"])
        bucket[1] += 1
    latencies = sorted(row["seconds"] for row in scored if row.get("seconds") is not None)
    return {
        "rows": len(rows),
        "scored": len(scored),
        "errors": len(rows) - len(scored),
        "correct": correct,
        "accuracy": round(correct / len(scored), 4) if scored else None,
        "by_category": {
            name: {"correct": c, "rows": n, "accuracy": round(c / n, 4)}
            for name, (c, n) in sorted(by_category.items())
        },
        "seconds_p50": _percentile(latencies, 0.50),
        "seconds_p95": _percentile(latencies, 0.95),
    }


def _percentile(sorted_values: list[float], q: float) -> float | None:
    if not sorted_values:
        return None
    index = min(len(sorted_values) - 1, max(0, round(q * (len(sorted_values) - 1))))
    return round(sorted_values[index], 3)


def sign_test(fixed: int, regressed: int) -> float:
    """Two-sided exact test on the rows that changed (McNemar). 1.0 when nothing changed."""
    n = fixed + regressed
    if n == 0:
        return 1.0
    k = min(fixed, regressed)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def compare(before: dict, after: dict) -> dict:
    """Row-by-row difference between two result files of the same eval set."""
    a = {row["id"]: row for row in before["rows"] if not row.get("error")}
    b = {row["id"]: row for row in after["rows"] if not row.get("error")}
    shared = sorted(set(a) & set(b))
    fixed = [i for i in shared if not a[i]["correct"] and b[i]["correct"]]
    regressed = [i for i in shared if a[i]["correct"] and not b[i]["correct"]]
    correct_before = sum(1 for i in shared if a[i]["correct"])
    correct_after = sum(1 for i in shared if b[i]["correct"])
    by_category: dict[str, list[int]] = {}
    for i in fixed:
        by_category.setdefault(b[i].get("category") or "(none)", [0, 0])[0] += 1
    for i in regressed:
        by_category.setdefault(b[i].get("category") or "(none)", [0, 0])[1] += 1
    return {
        "shared_rows": len(shared),
        "only_in_before": len(set(a) - set(b)),
        "only_in_after": len(set(b) - set(a)),
        "correct_before": correct_before,
        "correct_after": correct_after,
        "fixed": fixed,
        "regressed": regressed,
        "by_category": {name: {"fixed": f, "regressed": r} for name, (f, r) in sorted(by_category.items())},
        "p_value": round(sign_test(len(fixed), len(regressed)), 4),
    }
