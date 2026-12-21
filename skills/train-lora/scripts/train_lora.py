# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch",
#   "transformers>=4.44",
#   "peft>=0.12",
#   "accelerate",
#   "bitsandbytes>=0.43; sys_platform != 'darwin'",
# ]
#
# # PyPI's Windows wheels of PyTorch are CPU-only, so on Windows take the CUDA build from
# # PyTorch's own index. Linux wheels on PyPI already include CUDA.
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu126", marker = "sys_platform == 'win32'" }]
# ///
"""Train a LoRA adapter on a chat-format JSONL dataset, scoring the loss on the answers only.

It refuses to start when the dataset has not been checked, was edited after the check, or
was built from a prompt that has since changed (see check_dataset.py). The adapter and a
run.json with every setting are written to <runs-dir>/<name>/, and the run is added to
<runs-dir>/runs.jsonl.

Exit codes: 0 ok, 1 failed, 2 bad arguments, 4 dataset or prompt is stale.
Run with uv:  uv run train_lora.py --base <hf-model-id> --train train.jsonl --name my-task-v1 \
                  --prompt-file prompt.txt
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lorakit import EXIT_BAD_ARGS, EXIT_FAILED, EXIT_OK, EXIT_STALE, utf8_stdio  # noqa: E402
from lorakit import data, ledger, mask  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a LoRA adapter (QLoRA by default).")
    parser.add_argument("--base", required=True,
                        help="base model: a Hugging Face id or a local folder. Use the unquantized model "
                             "that your serving model was made from")
    parser.add_argument("--train", required=True, type=Path, help="training set (chat-format JSONL)")
    parser.add_argument("--name", required=True, help="name for this adapter, e.g. <task>-v1")
    parser.add_argument("--prompt-file", type=Path, action="append", default=[],
                        help="same file(s) given to check_dataset.py")
    parser.add_argument("--prompt-key", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--runs-dir", type=Path, default=Path("lora-runs"))
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--target-modules", default="all-linear",
                        help="'all-linear' or a comma-separated list of module names")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--warmup", type=float, default=0.05, help="share of steps spent warming up")
    parser.add_argument("--max-len", type=int, default=4096, help="rows longer than this many tokens are left out")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-4bit", action="store_true", help="load the base in 16-bit instead of 4-bit")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda",
                        help="cpu is only for a smoke test of the pipeline with a tiny model")
    parser.add_argument("--allow-stale", action="store_true",
                        help="train even if the dataset or prompt check fails (the reason is recorded)")
    parser.add_argument("--dry-run", action="store_true",
                        help="tokenise and report what would be trained, without loading the model")
    args = parser.parse_args()
    for name in ("batch", "grad_accum", "rank", "alpha", "max_len"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    if not args.epochs > 0:
        parser.error("--epochs must be greater than 0")
    if args.lr <= 0:
        parser.error("--lr must be greater than 0")
    if not 0 <= args.warmup < 1:
        parser.error("--warmup is a share of the steps: at least 0 and below 1")
    if not 0 <= args.dropout < 1:
        parser.error("--dropout must be at least 0 and below 1")
    return args


def main() -> int:
    utf8_stdio()
    args = parse_args()
    for path in [args.train, *args.prompt_file]:
        if not path.is_file():
            print(f"FAILED: no such file: {path}")
            return EXIT_BAD_ARGS

    reasons = data.staleness(args.train, args.prompt_file, args.prompt_key)
    if reasons:
        for reason in reasons:
            print(f"STALE: {reason}")
        if not args.allow_stale:
            print("FAILED: not training on a stale dataset. Fix the above, or pass --allow-stale to override")
            return EXIT_STALE

    out_dir = args.runs_dir / args.name
    if (out_dir / "adapter").exists() and not args.dry_run:
        print(f"FAILED: {out_dir} already holds an adapter. Pick a new --name; old runs are never overwritten")
        return EXIT_BAD_ARGS

    try:
        rows = data.load_rows(args.train)
    except ValueError as exc:
        print(f"FAILED: {exc}")
        return EXIT_FAILED

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    if tokenizer.chat_template is None:
        print(f"FAILED: {args.base} has no chat template, so the rows cannot be rendered the way it will be served")
        return EXIT_FAILED
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    examples, stats = mask.encode_all(tokenizer, [row.messages for row in rows], args.max_len)
    micro_steps = math.ceil(math.ceil(len(examples) / args.batch) * args.epochs)
    steps = math.ceil(micro_steps / args.grad_accum)
    print(f"rows used {stats['rows_used']} of {len(rows)} "
          f"({stats['rows_too_long']} longer than {args.max_len} tokens and left out)")
    print(f"tokens {stats['tokens']:,}, of which trained on {stats['trained_tokens']:,} "
          f"({stats['trained_share']:.1%}); longest row {stats['longest_row_tokens']} tokens")
    if stats["rows_with_fallback_boundary"]:
        print(f"WARNING: for {stats['rows_with_fallback_boundary']} row(s) the chat template did not render the "
              "prompt as a prefix of the full conversation; the answer boundary was set by hand. "
              "Check one row before trusting the run")
    print(f"optimizer steps {steps}")
    if not examples:
        print("FAILED: no rows left to train on")
        return EXIT_FAILED
    if args.dry_run:
        print("DRY RUN: nothing was trained")
        return EXIT_OK

    return train(args, tokenizer, examples, stats, steps, out_dir, reasons)


def train(args, tokenizer, examples, stats, steps, out_dir: Path, stale_reasons: list[str]) -> int:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, get_cosine_schedule_with_warmup

    on_gpu = args.device == "cuda"
    if on_gpu and not torch.cuda.is_available():
        print("FAILED: PyTorch sees no CUDA GPU. If this machine has one, the installed PyTorch is a CPU build: "
              "run this script with a Python environment that has a CUDA build of PyTorch")
        return EXIT_FAILED

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if on_gpu:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if dtype == torch.float16:
            print("NOTE: this GPU has no bfloat16; training in float16 with loss scaling")
    else:
        dtype = torch.float32
        print("WARNING: training on the CPU in 32-bit. This only makes sense as a smoke test with a tiny model")

    # The keyword for the weight type was renamed from torch_dtype to dtype in transformers 5.
    import transformers
    dtype_arg = {"dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype": dtype}

    if not on_gpu:
        model = AutoModelForCausalLM.from_pretrained(args.base, **dtype_arg)
    elif args.no_4bit:
        model = AutoModelForCausalLM.from_pretrained(args.base, device_map={"": 0}, **dtype_arg)
    else:
        from transformers import BitsAndBytesConfig

        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
        model = AutoModelForCausalLM.from_pretrained(args.base, quantization_config=quant, device_map={"": 0})
        model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False

    targets = args.target_modules if args.target_modules == "all-linear" else args.target_modules.split(",")
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
        target_modules=targets, bias="none", task_type="CAUSAL_LM"))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable parameters {trainable:,}")

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(args.warmup * steps), steps)

    # Rows of similar length share a batch, so little of each batch is padding.
    order = sorted(range(len(examples)), key=lambda i: len(examples[i]["input_ids"]))
    batches = [order[i:i + args.batch] for i in range(0, len(order), args.batch)]

    model.train()
    if on_gpu:
        torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    done, micro, recent, last_loss = 0, 0, [], None
    rng = random.Random(args.seed)
    total_micro = math.ceil(len(batches) * args.epochs)
    # float16 (GPUs without bfloat16, e.g. T4, V100) needs loss scaling or small gradients
    # round to zero and the adapter quietly learns nothing. A no-op for bfloat16 and the CPU.
    scaler = torch.amp.GradScaler("cuda", enabled=on_gpu and dtype == torch.float16)
    optimizer.zero_grad(set_to_none=True)
    while micro < total_micro:
        rng.shuffle(batches)
        for batch_ids in batches:
            if micro >= total_micro:
                break
            padded = mask.pad_batch([examples[i] for i in batch_ids], tokenizer.pad_token_id)
            batch = {key: torch.tensor(value, device=args.device) for key, value in padded.items()}
            with torch.autocast(args.device, dtype=dtype, enabled=on_gpu):
                loss = model(**batch).loss
            if not torch.isfinite(loss):
                print(f"FAILED: the loss became {loss.item()} at step {done}; lower --lr")
                return EXIT_FAILED
            scaler.scale(loss / args.grad_accum).backward()
            recent.append(loss.item())
            micro += 1
            if micro % args.grad_accum == 0 or micro == total_micro:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                done += 1
                if done % 10 == 0 or micro == total_micro:
                    last_loss = sum(recent) / len(recent)
                    recent = []
                    elapsed = time.monotonic() - started
                    print(f"step {done}/{steps}  loss {last_loss:.4f}  {elapsed / done:.2f} s/step", flush=True)

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    meta = data.read_meta(args.train) or {}
    run = {
        "kind": "train", "name": args.name, "base_model": args.base,
        "train_file": args.train.name, "dataset_sha256": data.sha256_file(args.train),
        "prompt_fingerprint": meta.get("prompt_fingerprint"),
        "rows": stats["rows_used"], "rows_too_long": stats["rows_too_long"],
        "trained_share": stats["trained_share"],
        "epochs": args.epochs, "rank": args.rank, "alpha": args.alpha, "dropout": args.dropout,
        "target_modules": args.target_modules, "lr": args.lr, "batch": args.batch,
        "grad_accum": args.grad_accum, "max_len": args.max_len, "seed": args.seed,
        "four_bit": on_gpu and not args.no_4bit, "steps": done, "final_loss": last_loss,
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if on_gpu else None,
        "minutes": round((time.monotonic() - started) / 60, 1),
        "gpu": torch.cuda.get_device_name(0) if on_gpu else "cpu", "adapter": str(adapter_dir),
        "trained_despite": stale_reasons,
    }
    (out_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    ledger.append(args.runs_dir, run)
    memory = f", peak GPU memory {run['peak_gpu_gb']} GB" if on_gpu else ""
    shown_loss = "-" if last_loss is None else f"{last_loss:.4f}"
    print(f"final loss {shown_loss}{memory}, {run['minutes']} min")
    print(f"ADAPTER_DIR: {adapter_dir}")
    print("Not a result yet: serve the adapter and score it with eval_adapter.py on the same eval file as the baseline")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
