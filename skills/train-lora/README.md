# train-lora

A Claude Code skill for fine-tuning a small open model with a LoRA adapter for one narrow task,
and for proving the result with numbers instead of impressions.

```
/train-lora check train.jsonl against eval.jsonl
/train-lora is my adapter better than the base model on eval.jsonl?
```

You don't have to type the command: ask Claude to fine-tune a model, check a dataset or compare
two adapters, and it picks the skill on its own.

---

## Contents

- [Why](#why)
- [Install](#install)
- [Walkthrough](#walkthrough)
- [Dataset format](#dataset-format)
- [The scripts](#the-scripts)
- [What the checks catch](#what-the-checks-catch)
- [Building a dataset](#building-a-dataset)
- [Status](#status)
- [Limitations](#limitations)

---

## Why

Training an adapter is the easy part. What goes wrong is around it:

- The eval set overlaps the training set, so the score measures memory.
- The prompt is edited after the dataset was built, so the adapter is fitted to a prompt that is
  no longer sent, and nothing reports it.
- The loss is computed over the whole row. In a narrow task the answer is a few percent of the
  tokens, so the model is mostly trained to recite its own system prompt.
- A two-point gain is reported as a win when re-running the eval moves the score by as much.
- Nobody remembers which adapter was trained on what.

This skill puts a check in front of each of these and keeps a ledger of every run.

## Install

From the repository root:

```bash
python install.py train-lora
```

Requires [uv](https://docs.astral.sh/uv/). Checking, scoring and comparing use only the Python
standard library. Training needs an NVIDIA GPU and downloads PyTorch, Transformers and PEFT on
first run.

## Walkthrough

The example task turns a recipe ingredient line into JSON. Everything except step 3 runs on a
laptop.

**1. Make the data.**

```bash
cd skills/train-lora/examples/ingredients
uv run gen_dataset.py --rows 600 --seed 1 --out train.jsonl
uv run gen_dataset.py --rows 150 --seed 2 --out eval.jsonl --avoid train.jsonl
```

**2. Check it.**

```bash
uv run ../../scripts/check_dataset.py train.jsonl --eval eval.jsonl --prompt-file prompt.txt --json-output
```

```
train.jsonl: 600 rows
  distinct system prompts   599
  distinct labels           568 (most common is 0.8% of rows)
  exact duplicate rows      0
  label share of characters 6.0%
  category unit: 120
  ...
eval.jsonl: 150 rows, 0 also in training, 0 near-duplicates
prompt fingerprint: e152dc5b755a9c4d
OK: wrote train.jsonl.meta.json
```

**3. Score the base model first.** Serve it behind any OpenAI-compatible endpoint, then:

```bash
uv run ../../scripts/eval_adapter.py --model <base model name> --eval eval.jsonl
```

If it is already good enough, stop here.

**4. Train.**

```bash
uv run ../../scripts/train_lora.py --base <hf-model-id> --train train.jsonl \
    --name ingredients-v1 --prompt-file prompt.txt
```

It prints how much of the data is actually trained on before it starts, for example
`tokens 12,713, of which trained on 1,053 (8.3%)`, and writes the adapter to
`lora-runs/ingredients-v1/adapter/`.

If `prompt.txt` was edited after step 2, it stops:

```
STALE: the prompt changed since the dataset was built (fingerprint e152dc5b755a9c4d then, d6c59d5e536308d6 now): regenerate the dataset from the current prompt
FAILED: not training on a stale dataset. Fix the above, or pass --allow-stale to override
```

**5. Serve the adapter and score it on the same file.** With vLLM that is
`--enable-lora --lora-modules ingredients-v1=lora-runs/ingredients-v1/adapter`.

```bash
uv run ../../scripts/eval_adapter.py --model ingredients-v1 --eval eval.jsonl
```

**6. Compare.**

```bash
uv run ../../scripts/eval_adapter.py --compare <base>/results.json <adapter>/results.json
```

The output has this shape (these numbers come from a stand-in server used to test the scripts,
not from a trained model):

```
before: base  121/150  (80.7%)
after:  tuned  148/150  (98.7%)
fixed 27, regressed 0, net +27
  unit_not_allowed         fixed 18, regressed 0
  ...
sign test on the changed rows: p < 0.0001 (unlikely to be chance)
```

**7. See what has been tried.**

```bash
uv run ../../scripts/runs.py
```

## Dataset format

JSONL, one object per line. The last message is the label.

```json
{"category": "fraction", "messages": [
  {"role": "system", "content": "You turn one line from a recipe's ingredient list into JSON. ..."},
  {"role": "user", "content": "1/2 cup flour"},
  {"role": "assistant", "content": "{\"quantity\": 0.5, \"unit\": \"cup\", \"item\": \"flour\"}"}]}
```

- `category` is optional; scores are broken down by it.
- `id` is optional; without it, a row's id is a hash of its system and user text.
- The system message should be exactly what the model is served with.

## The scripts

| Script | Purpose | Key options |
|---|---|---|
| `check_dataset.py` | Validate; check leakage; write `<dataset>.meta.json` | `--eval`, `--prompt-file`, `--prompt-key`, `--json-output`, `--json` |
| `train_lora.py` | Train the adapter (4-bit QLoRA by default) | `--base`, `--name`, `--epochs 2`, `--rank 16`, `--lr 2e-4`, `--batch 4`, `--grad-accum 4`, `--max-len 4096`, `--dry-run`, `--no-4bit`, `--allow-stale` |
| `eval_adapter.py` | Score by exact match, or compare two scores | `--endpoint`, `--match auto\|json\|text`, `--unordered-lists`, `--concurrency`, `--limit`, `--extra-body`, `--compare A B` |
| `runs.py` | List training runs and scores | `--runs-dir`, `--json` |

Everything a run produces goes under `lora-runs/` in the current directory:

```
lora-runs/
├── runs.jsonl                  one line per training run and per evaluation
├── <name>/adapter/             the adapter and tokenizer files
├── <name>/run.json             every setting, the loss, peak GPU memory, minutes
└── evals/<model>-<time>/results.json   every row: expected, got, correct, seconds
```

**Scoring.** No judge model is used. When the label is JSON, the answer is parsed and compared
by value, so key order and spacing don't matter, but a missing or extra key does. `true` and `1` are different values. A code fence
(multi-line or on one line) or a `<think>` block around the answer is removed first. Requests that fail are counted
separately and left out of the accuracy.

**Comparing.** `--compare` matches rows by id and reports which were fixed and which regressed.
The p-value is an exact two-sided sign test on the rows that changed. Above 0.05, treat the two
models as tied on this eval set.

**API keys.** No key is sent unless you name the environment variable that holds it, e.g.
`--api-key-env MY_SERVER_KEY`. So a key kept in the environment for another service never goes to
the endpoint by accident. The key is never written to a file or printed.

**Results are never overwritten.** Each scoring run gets its own folder; two runs of the same
model in the same second get `-2`, `-3` suffixes. With `--out`, a folder that already holds a
`results.json` is refused.

## What the checks catch

| Check | Result |
|---|---|
| A row is not valid JSON, has no label, or has an unknown role | error, with the line number |
| The same prompt appears with two different labels | error |
| A label is not valid JSON (with `--json-output`) | error |
| An eval question also appears in the training set | error |
| Eval questions that are near-duplicates of training questions (over 10%) | warning |
| Every row has the same system prompt | warning |
| One label makes up more than 40% of the rows | warning |
| More than 5% exact duplicate rows | warning |
| A category has fewer than 5 rows | warning |
| No `--prompt-file` given | warning |
| Repeated row ids in the eval set | error (rows are compared by id) |
| Dataset edited after the check, prompt file changed since the check, or the check and training given different `--prompt-file` sets | refuses to train, exit 4 |
| A row longer than `--max-len` tokens | left out and counted; never cut, since the answer is at the end |

## Building a dataset

`examples/ingredients/gen_dataset.py` is about 170 lines and shows three habits:

1. **Labels by construction.** Each builder makes the question and its label from the same
   values, and asserts the label is consistent. No larger model is asked for the answers, so
   the adapter is not capped at that model's mistakes.
2. **A control for every rule.** `b_unit_not_allowed` looks like `b_unit`, but the unit word is
   missing from that row's allowed list, so it belongs to the item. Without the control the
   model learns "a unit word is a unit" instead of "read the list".
3. **Vary per row what varies at run time.** The allowed units are sampled for every row, which
   is why the check reports 599 distinct system prompts in 600 rows.

Generate the held-out set with a different seed and `--avoid train.jsonl`.

## Status

- Dataset checks, scoring, comparison and the ledger: covered by unit tests
  (`python -m unittest discover -s tests` from this folder) and run end to end on Linux.
- Training: the full loop was run on CPU with a 135M-parameter model (`--device cpu`), which
  exercises tokenising, answer-only loss, LoRA setup, optimisation and saving. **The 4-bit GPU
  path has not been run yet.** Treat the first GPU run as a test.
- Windows and macOS: not yet tested. macOS has no CUDA, so only the non-training scripts apply.

## Limitations

- Exact-match scoring suits tasks with one right answer. It does not suit free-text answers.
- One GPU, one adapter per run. No multi-GPU, no hyperparameter search.
- Text only: no images or audio in the rows.
- Rows longer than `--max-len` are dropped, not truncated.
- The near-duplicate check compares word sets, which is weak for very short questions.
- The prompt check compares the prompt files at check time with the prompt files at training
  time. It can't tell whether the dataset's rows were really rendered from those files, so
  regenerate the dataset whenever you change the prompt, then check it again.
- On Windows the script takes PyTorch's CUDA 12.6 build from download.pytorch.org (PyPI's
  Windows wheels are CPU-only); this has been resolved but not run. If PyTorch still reports no
  CUDA GPU, run `train_lora.py` from a Python environment that already has a CUDA build.
- On GPUs without bfloat16 (T4, V100) training runs in float16 with loss scaling; not yet run.
