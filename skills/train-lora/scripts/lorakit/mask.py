"""Turn a chat row into token ids and labels so that only the answer is trained on.

In a narrow task most of each row is the system prompt. Scoring the model on reproducing
it teaches recitation and drowns the few answer tokens, so every prompt token gets the
label -100 (ignored by the loss) and only the assistant's tokens are scored.
"""
from __future__ import annotations

IGNORE = -100


def _ids(encoded) -> list[int]:
    """apply_chat_template returns a list in some versions and a mapping in others."""
    if hasattr(encoded, "keys") and "input_ids" in encoded:
        encoded = encoded["input_ids"]
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if encoded and isinstance(encoded[0], (list, tuple)):
        encoded = encoded[0]
    return list(encoded)


def encode(tokenizer, messages: list[dict]) -> dict:
    """Returns input_ids, labels and how the answer boundary was found.

    Preferred: tokenise the whole conversation and the conversation without the answer;
    whatever the first adds over the second is the answer, including the end-of-turn
    token the chat template puts after it. If the template does not render the prompt as
    a prefix of the full text, fall back to prompt + answer + eos.
    """
    prompt_ids = _ids(tokenizer.apply_chat_template(
        messages[:-1], tokenize=True, add_generation_prompt=True))
    full_ids = _ids(tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False))

    if len(full_ids) > len(prompt_ids) and full_ids[:len(prompt_ids)] == prompt_ids:
        answer_ids = full_ids[len(prompt_ids):]
        boundary = "template"
    else:
        answer_ids = _ids(tokenizer(messages[-1]["content"], add_special_tokens=False)["input_ids"])
        eos = getattr(tokenizer, "eos_token_id", None)
        if eos is not None:
            answer_ids = answer_ids + [eos]
        boundary = "fallback"

    return {
        "input_ids": prompt_ids + answer_ids,
        "labels": [IGNORE] * len(prompt_ids) + answer_ids,
        "boundary": boundary,
    }


def encode_all(tokenizer, rows: list[list[dict]], max_len: int) -> tuple[list[dict], dict]:
    """Encode every row. A row longer than `max_len` is left out, never cut: cutting would
    remove the answer, which sits at the end."""
    examples, too_long, fallbacks, trained, total = [], 0, 0, 0, 0
    for messages in rows:
        example = encode(tokenizer, messages)
        if len(example["input_ids"]) > max_len:
            too_long += 1
            continue
        fallbacks += example.pop("boundary") == "fallback"
        trained += sum(1 for label in example["labels"] if label != IGNORE)
        total += len(example["input_ids"])
        examples.append(example)
    stats = {
        "rows_used": len(examples),
        "rows_too_long": too_long,
        "rows_with_fallback_boundary": fallbacks,
        "tokens": total,
        "trained_tokens": trained,
        "trained_share": round(trained / total, 4) if total else 0.0,
        "longest_row_tokens": max((len(e["input_ids"]) for e in examples), default=0),
    }
    return examples, stats


def pad_batch(examples: list[dict], pad_id: int) -> dict:
    """Right-pad a batch to its longest row. Returns plain lists; the caller makes tensors."""
    width = max(len(example["input_ids"]) for example in examples)
    batch = {"input_ids": [], "attention_mask": [], "labels": []}
    for example in examples:
        gap = width - len(example["input_ids"])
        batch["input_ids"].append(example["input_ids"] + [pad_id] * gap)
        batch["attention_mask"].append([1] * len(example["input_ids"]) + [0] * gap)
        batch["labels"].append(example["labels"] + [IGNORE] * gap)
    return batch
