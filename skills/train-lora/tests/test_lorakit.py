"""Tests for the parts that need no GPU. Run from the skill folder:

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from lorakit import data, ledger, mask, score  # noqa: E402


def row(user: str, answer: str, system: str = "sys", category: str = "") -> dict:
    return {"category": category, "messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
        {"role": "assistant", "content": answer},
    ]}


def write_jsonl(folder: Path, name: str, rows: list) -> Path:
    path = folder / name
    with open(path, "w", encoding="utf-8") as handle:
        for item in rows:
            handle.write((item if isinstance(item, str) else json.dumps(item)) + "\n")
    return path


class DataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def check(self, rows, **kwargs) -> data.Report:
        report = data.Report()
        loaded = data.load_rows(write_jsonl(self.tmp, "train.jsonl", rows), report)
        data.check_rows(loaded, report, **kwargs)
        return report

    def test_clean_dataset_has_no_errors(self):
        report = self.check([row(f"q{i}", f'{{"n": {i}}}') for i in range(10)], json_output=True)
        self.assertEqual(report.errors, [])
        self.assertEqual(report.stats["rows"], 10)

    def test_malformed_rows_are_reported_with_line_numbers(self):
        report = self.check([
            row("ok", "a"),
            "not json",
            {"messages": [{"role": "user", "content": "no label"}]},
            {"messages": [{"role": "user", "content": "q"}, {"role": "user", "content": "q2"}]},
            {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "  "}]},
            {"messages": [{"role": "tool", "content": "x"}, {"role": "assistant", "content": "a"}]},
        ])
        text = "\n".join(report.errors)
        for line in (2, 3, 4, 5, 6):
            self.assertIn(f"train.jsonl:{line}:", text)
        self.assertEqual(report.stats["rows"], 1)

    def test_one_prompt_with_two_labels_is_an_error(self):
        report = self.check([row("same", "a"), row("same", "b"), row("other", "c")])
        self.assertTrue(any("two different labels" in e for e in report.errors))

    def test_same_question_under_different_system_prompts_is_not_a_conflict(self):
        report = self.check([row("same", "a", system="s1"), row("same", "b", system="s2")])
        self.assertEqual(report.errors, [])

    def test_non_json_label_fails_only_when_json_is_required(self):
        rows = [row("q", "plain text")]
        self.assertEqual(self.check(rows).errors, [])
        self.assertTrue(self.check(rows, json_output=True).errors)

    def test_constant_system_prompt_and_dominant_label_warn(self):
        report = self.check([row(f"q{i}", "same" if i < 45 else f"a{i}") for i in range(60)])
        joined = "\n".join(report.warnings)
        self.assertIn("same system prompt", joined)
        self.assertIn("one label is", joined)

    def test_leakage_exact_is_error_and_near_is_counted(self):
        train = data.load_rows(write_jsonl(self.tmp, "t.jsonl", [
            row("two cups of plain white flour", "a"), row("three eggs", "b")]))
        evaluation = data.load_rows(write_jsonl(self.tmp, "e.jsonl", [
            row("Three Eggs", "b"),
            row("two cups of plain white flour please", "a"),
            row("a pinch of salt", "c")]))
        report = data.Report()
        data.check_leakage(train, evaluation, report)
        self.assertEqual(report.stats["eval_exact_overlap"], 1)
        self.assertEqual(report.stats["eval_near_duplicates"], 0)   # 6 of 7 tokens shared is below 0.9
        self.assertTrue(report.errors)

        report = data.Report()
        near = data.load_rows(write_jsonl(self.tmp, "e2.jsonl", [row("two cups of plain white flour!", "a")]))
        data.check_leakage(train, near, report)
        self.assertEqual(report.stats["eval_exact_overlap"], 0)
        self.assertEqual(report.stats["eval_near_duplicates"], 1)

    def test_fingerprint_ignores_line_endings_and_sees_edits(self):
        a = self.tmp / "prompt.txt"
        a.write_bytes(b"line one\nline two\n")
        first = data.prompt_fingerprint([a])
        a.write_bytes(b"line one\r\nline two\r\n")
        self.assertEqual(first, data.prompt_fingerprint([a]))
        a.write_bytes(b"line one\nline 2\n")
        self.assertNotEqual(first, data.prompt_fingerprint([a]))
        self.assertNotEqual(first, data.prompt_fingerprint([a], ["mode=strict"]))
        self.assertIsNone(data.prompt_fingerprint([]))

    def test_staleness(self):
        prompt = self.tmp / "prompt.txt"
        prompt.write_text("v1\n", encoding="utf-8")
        train = write_jsonl(self.tmp, "train.jsonl", [row("q", "a")])
        self.assertIn("has not been checked", data.staleness(train, [prompt], [])[0])

        report = data.Report()
        data.check_rows(data.load_rows(train, report), report)
        data.write_meta(train, report, data.prompt_fingerprint([prompt]), [prompt], [], "now")
        self.assertEqual(data.staleness(train, [prompt], []), [])

        prompt.write_text("v2\n", encoding="utf-8")
        self.assertIn("prompt changed", data.staleness(train, [prompt], [])[0])
        self.assertIn("cannot be compared", data.staleness(train, [], [])[0])

        prompt.write_text("v1\n", encoding="utf-8")
        write_jsonl(self.tmp, "train.jsonl", [row("q", "a"), row("q2", "b")])
        self.assertIn("changed after it was checked", data.staleness(train, [prompt], [])[0])

    def test_checked_without_prompt_file_but_trained_with_one_is_stale(self):
        prompt = self.tmp / "prompt.txt"
        prompt.write_text("v1\n", encoding="utf-8")
        train = write_jsonl(self.tmp, "train.jsonl", [row("q", "a")])
        report = data.Report()
        data.check_rows(data.load_rows(train, report), report)
        data.write_meta(train, report, None, [], [], "now")
        self.assertEqual(data.staleness(train, [], []), [])
        self.assertIn("checked without --prompt-file", data.staleness(train, [prompt], [])[0])

    def test_a_byte_order_mark_is_accepted(self):
        path = self.tmp / "bom.jsonl"
        path.write_bytes(b"\xef\xbb\xbf" + json.dumps(row("q", "a")).encode("utf-8") + b"\n")
        report = data.Report()
        self.assertEqual(len(data.load_rows(path, report)), 1)
        self.assertEqual(report.errors, [])

    def test_repeated_ids_are_counted_per_file(self):
        report = data.Report()
        path = write_jsonl(self.tmp, "e.jsonl", [row("q", "a"), row("q", "a"), row("r", "b")])
        data.load_rows(path, report)
        self.assertEqual(report.stats["repeated_ids"], {str(path): 1})

    def test_near_duplicates_work_beyond_ascii(self):
        self.assertEqual(data._tokens("Crème brûlée, 2 portions"), frozenset({"crème", "brûlée", "2", "portions"}))
        self.assertEqual(len(data._tokens("一杯 牛乳")), 2)


class ScoreTests(unittest.TestCase):
    def test_json_is_compared_by_value(self):
        self.assertTrue(score.matches('{"a": 1, "b": [1, 2]}', '{ "b":[1,2], "a":1.0 }'))
        self.assertFalse(score.matches('{"a": 1}', '{"a": 2}'))
        self.assertFalse(score.matches('{"a": 1}', '{"a": 1, "extra": true}'))
        self.assertFalse(score.matches('{"a": null}', '{"a": 0}'))
        self.assertFalse(score.matches('{"a": 1}', "not json"))

    def test_list_order_matters_unless_told_otherwise(self):
        self.assertFalse(score.matches("[1, 2]", "[2, 1]"))
        self.assertTrue(score.matches("[1, 2]", "[2, 1]", unordered_lists=True))
        self.assertTrue(score.matches('{"x": [{"k": 2}, {"k": 1}]}', '{"x": [{"k": 1}, {"k": 2}]}',
                                      unordered_lists=True))

    def test_fences_and_reasoning_blocks_are_removed(self):
        self.assertTrue(score.matches('{"a": 1}', '```json\n{"a": 1}\n```'))
        self.assertTrue(score.matches('{"a": 1}', '<think>hmm\nlet me see</think>\n{"a": 1}'))
        self.assertTrue(score.matches("yes", "  yes \n"))

    def test_modes(self):
        self.assertFalse(score.matches('{"a": 1}', '{"a":1}', mode="text"))
        with self.assertRaises(ValueError):
            score.matches("plain", "plain", mode="json")
        self.assertTrue(score.matches("plain", "plain", mode="auto"))

    def test_sign_test(self):
        self.assertEqual(score.sign_test(0, 0), 1.0)
        self.assertEqual(score.sign_test(5, 5), 1.0)
        self.assertAlmostEqual(score.sign_test(10, 0), 2 / 2 ** 10)
        self.assertAlmostEqual(score.sign_test(1, 0), 1.0)
        self.assertAlmostEqual(score.sign_test(8, 2), 2 * (1 + 10 + 45) / 2 ** 10)

    def test_summarise_leaves_errors_out_of_the_accuracy(self):
        rows = [
            {"correct": True, "error": None, "category": "a", "seconds": 1.0},
            {"correct": False, "error": None, "category": "a", "seconds": 3.0},
            {"correct": False, "error": "timeout", "category": "b", "seconds": None},
        ]
        summary = score.summarise(rows)
        self.assertEqual((summary["scored"], summary["errors"], summary["correct"]), (2, 1, 1))
        self.assertEqual(summary["accuracy"], 0.5)
        self.assertNotIn("b", summary["by_category"])

    def test_booleans_are_not_numbers(self):
        self.assertFalse(score.matches('{"a": 1}', '{"a": true}'))
        self.assertFalse(score.matches("0", "false"))
        self.assertTrue(score.matches('{"a": true}', '{"a": true}'))
        self.assertTrue(score.matches("[true, 1]", "[1, true]", unordered_lists=True))
        self.assertFalse(score.matches("[true, true]", "[1, true]", unordered_lists=True))

    def test_one_line_fence_is_removed(self):
        self.assertTrue(score.matches('{"a": 1}', '```json {"a": 1}```'))
        self.assertTrue(score.matches('{"a": 1}', '```{"a": 1}```'))
        self.assertTrue(score.matches("yes", "```yes```", "text"))

    def test_compare_refuses_repeated_ids(self):
        rows = [{"id": "a", "correct": True, "error": None}, {"id": "a", "correct": False, "error": None}]
        with self.assertRaises(ValueError):
            score.compare({"rows": rows}, {"rows": rows})

    def test_compare(self):
        def result(model, flags):
            return {"model": model, "rows": [
                {"id": str(i), "correct": ok, "error": None, "category": "c"} for i, ok in enumerate(flags)]}
        diff = score.compare(result("a", [True, False, False, True]), result("b", [True, True, True, False]))
        self.assertEqual(diff["fixed"], ["1", "2"])
        self.assertEqual(diff["regressed"], ["3"])
        self.assertEqual((diff["correct_before"], diff["correct_after"]), (2, 3))
        self.assertEqual(diff["by_category"], {"c": {"fixed": 2, "regressed": 1}})


class StubTokenizer:
    """One token per character, with a turn marker before each message and after each answer."""
    eos_token_id = 0
    START = {"system": 1, "user": 2, "assistant": 3}
    END = 4

    def __init__(self, prefix_safe: bool = True, as_mapping: bool = False):
        self.prefix_safe = prefix_safe
        self.as_mapping = as_mapping

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(ch) for ch in text]}

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        ids = []
        for message in messages:
            ids += [self.START[message["role"]]] + [ord(ch) for ch in message["content"]] + [self.END]
        if add_generation_prompt:
            ids += [self.START["assistant"]]
            if not self.prefix_safe:
                ids += [99]          # e.g. a template that opens a reasoning block when generating
        return {"input_ids": ids} if self.as_mapping else ids


class MaskTests(unittest.TestCase):
    messages = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "ok"}]

    def test_only_the_answer_and_its_end_marker_are_trained(self):
        for as_mapping in (False, True):
            example = mask.encode(StubTokenizer(as_mapping=as_mapping), self.messages)
            self.assertEqual(example["boundary"], "template")
            trained = [t for t, label in zip(example["input_ids"], example["labels"]) if label != mask.IGNORE]
            self.assertEqual(trained, [ord("o"), ord("k"), StubTokenizer.END])
            self.assertEqual(len(example["input_ids"]), len(example["labels"]))
            self.assertEqual(example["labels"][:9], [mask.IGNORE] * 9)

    def test_fallback_when_the_prompt_is_not_a_prefix(self):
        example = mask.encode(StubTokenizer(prefix_safe=False), self.messages)
        self.assertEqual(example["boundary"], "fallback")
        trained = [label for label in example["labels"] if label != mask.IGNORE]
        self.assertEqual(trained, [ord("o"), ord("k"), StubTokenizer.eos_token_id])

    def test_long_rows_are_dropped_not_cut(self):
        long = [self.messages[0], {"role": "user", "content": "x" * 50}, self.messages[2]]
        examples, stats = mask.encode_all(StubTokenizer(), [self.messages, long], max_len=20)
        self.assertEqual((stats["rows_used"], stats["rows_too_long"]), (1, 1))
        self.assertEqual(stats["trained_tokens"], 3)
        self.assertNotIn("boundary", examples[0])

    def test_padding_is_ignored_by_the_loss(self):
        short = {"input_ids": [5, 6], "labels": [mask.IGNORE, 6]}
        long = {"input_ids": [5, 6, 7, 8], "labels": [mask.IGNORE, mask.IGNORE, 7, 8]}
        batch = mask.pad_batch([short, long], pad_id=0)
        self.assertEqual(batch["input_ids"][0], [5, 6, 0, 0])
        self.assertEqual(batch["attention_mask"][0], [1, 1, 0, 0])
        self.assertEqual(batch["labels"][0], [mask.IGNORE, 6, mask.IGNORE, mask.IGNORE])


class LedgerTests(unittest.TestCase):
    def test_table_flags_unscored_adapters_and_mixed_prompts(self):
        folder = Path(tempfile.mkdtemp())
        self.assertEqual(ledger.table(ledger.read(folder)), ["No runs recorded yet."])
        ledger.append(folder, {"kind": "train", "name": "t-v1", "base_model": "b", "rows": 10,
                               "epochs": 2, "rank": 16, "prompt_fingerprint": "aaaa"})
        ledger.append(folder, {"kind": "train", "name": "t-v2", "base_model": "b", "rows": 10,
                               "epochs": 2, "rank": 16, "prompt_fingerprint": "bbbb"})
        ledger.append(folder, {"kind": "eval", "model": "t-v1", "eval_file": "e.jsonl", "eval_sha256": "ff" * 32,
                               "accuracy": 0.9, "correct": 9, "scored": 10})
        ledger.append(folder, {"kind": "eval", "model": "base", "eval_file": "e.jsonl", "eval_sha256": "ff" * 32,
                               "accuracy": 0.5, "correct": 5, "scored": 10})
        text = "\n".join(ledger.table(ledger.read(folder)))
        self.assertIn("90.0%  (9/10)", text)
        self.assertEqual(text.count("no evaluation recorded"), 1)
        self.assertIn("Other evaluations (baselines)", text)
        self.assertIn("2 different prompts", text)
        self.assertNotIn("different eval files", text)

    def test_a_broken_line_is_skipped_not_fatal(self):
        folder = Path(tempfile.mkdtemp())
        ledger.append(folder, {"kind": "eval", "model": "m"})
        with open(folder / ledger.LEDGER, "a", encoding="utf-8") as handle:
            handle.write('{"kind": "ev\n')
        ledger.append(folder, {"kind": "eval", "model": "n"})
        self.assertEqual([e["model"] for e in ledger.read(folder)], ["m", "n"])


class _Stub(BaseHTTPRequestHandler):
    """An OpenAI-compatible endpoint that answers with the label it is told and records headers."""
    answers: dict = {}
    auth: list = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Stub.auth.append(self.headers.get("Authorization"))
        content = _Stub.answers.get(body["messages"][-1]["content"], "?")
        out = json.dumps({"choices": [{"message": {"role": "assistant", "content": content}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(out)


class ScriptTests(unittest.TestCase):
    """The command-line scripts, run as the skill runs them (they need no packages)."""

    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.endpoint = f"http://127.0.0.1:{cls.server.server_address[1]}/v1"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        _Stub.answers = {"q1": '{"a": 1}', "q2": '{"a": 2}'}
        _Stub.auth = []

    def run_script(self, name, *args, env=None):
        full_env = {**os.environ, **(env or {})}
        return subprocess.run([sys.executable, str(SCRIPTS / name), *map(str, args)], cwd=self.tmp,
                              capture_output=True, text=True, env=full_env, timeout=60)

    def evaluate(self, rows, *extra, env=None):
        path = write_jsonl(self.tmp, "eval.jsonl", rows)
        return self.run_script("eval_adapter.py", "--model", "m", "--eval", path,
                               "--endpoint", self.endpoint, *extra, env=env)

    def test_no_key_is_sent_unless_its_variable_is_named(self):
        rows = [row("q1", '{"a": 1}')]
        done = self.evaluate(rows, env={"OPENAI_API_KEY": "sk-should-not-leave"})
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(_Stub.auth, [None])
        done = self.evaluate(rows, "--api-key-env", "TRAIN_LORA_TEST_KEY", env={"TRAIN_LORA_TEST_KEY": "k1"})
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(_Stub.auth[-1], "Bearer k1")
        done = self.evaluate(rows, "--api-key-env", "TRAIN_LORA_UNSET_VAR")
        self.assertEqual(done.returncode, 2)
        self.assertIn("empty or not set", done.stdout)

    def test_runs_in_the_same_second_get_their_own_folders(self):
        rows = [row("q1", '{"a": 1}'), row("q2", '{"a": 2}')]
        for _ in range(3):
            self.assertEqual(self.evaluate(rows).returncode, 0)
        self.assertEqual(len(list((self.tmp / "lora-runs" / "evals").glob("*/results.json"))), 3)
        out = self.tmp / "fixed"
        self.assertEqual(self.evaluate(rows, "--out", out).returncode, 0)
        done = self.evaluate(rows, "--out", out)
        self.assertEqual(done.returncode, 2)
        self.assertIn("never overwritten", done.stdout)

    def test_match_json_with_a_text_label_is_refused_before_scoring(self):
        done = self.evaluate([row("q1", '{"a": 1}'), row("q2", "plain")], "--match", "json")
        self.assertEqual(done.returncode, 2)
        self.assertIn("line 2", done.stdout)
        self.assertEqual(_Stub.auth, [])  # nothing was sent

    def test_repeated_ids_are_refused(self):
        done = self.evaluate([row("q1", '{"a": 1}'), row("q1", '{"a": 1}')])
        self.assertEqual(done.returncode, 1)
        self.assertIn("more than once", done.stdout)

    def test_check_dataset_rejects_repeated_eval_ids(self):
        train = write_jsonl(self.tmp, "train.jsonl", [row(f"t{i}", str(i)) for i in range(3)])
        evaluation = write_jsonl(self.tmp, "eval.jsonl", [row("e", "1"), row("e", "1")])
        done = self.run_script("check_dataset.py", train, "--eval", evaluation)
        self.assertEqual(done.returncode, 1)
        self.assertIn("more than once in the eval set", done.stdout)

    def test_training_arguments_are_validated_before_anything_loads(self):
        for flag, value in (("--epochs", "0"), ("--batch", "0"), ("--lr", "-1"), ("--warmup", "1")):
            done = self.run_script("train_lora.py", "--base", "x", "--train", "t.jsonl", "--name", "n",
                                   flag, value)
            self.assertEqual(done.returncode, 2, flag)
            self.assertIn(flag, done.stderr)


if __name__ == "__main__":
    unittest.main()
