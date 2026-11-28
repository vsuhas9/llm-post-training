"""Sequence-level KD (Kim & Rush, 2016): let the teacher write the training data.

Reads prompts (chat ``messages`` without the assistant turn), has the teacher
generate an answer for each, optionally keeps only the answers that pass a
filter, and writes ``messages`` + the assistant turn, the same format as the
fine-tuning folder. The student is then fine-tuned on this file with ordinary
SFT.

The filter is the important part. It turns "copy the teacher" into "copy the
teacher when it's right". For text-to-SQL, the case study plugs in a function
that executes the generated SQL and compares it with the gold result.

Filter signature (``--filter package.module:function``):

    def keep(record: dict, completion: str) -> bool

``record`` is the full input line, including any extra keys you put there
(for example ``{"meta": {"db_id": ..., "gold_sql": ...}}``), and
``completion`` is the teacher's text. Return True to keep it.

Example:
    kd-generate --model Qwen/Qwen2.5-Coder-7B-Instruct --load-in-4bit \
        --input data/prompts.jsonl --output data/teacher_sft.jsonl \
        --filter my_filters:sql_executes_correctly --max-new-tokens 256
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Callable

import torch

from .data import iter_jsonl, prompt_text
from .models import load_causal_lm, load_tokenizer

FilterFn = Callable[[dict, str], bool]


def load_filter(spec: str | None) -> FilterFn | None:
    if not spec:
        return None
    if ":" not in spec:
        raise ValueError("--filter must look like 'package.module:function'")
    mod_name, fn_name = spec.split(":", 1)
    sys.path.insert(0, str(Path.cwd()))  # allow a filter module next to where you run the command
    fn = getattr(importlib.import_module(mod_name), fn_name)
    if not callable(fn):
        raise TypeError(f"{spec} is not callable")
    return fn


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="teacher model name or path")
    p.add_argument("--input", required=True, help="JSONL of {'messages': [...]} prompts (no assistant turn)")
    p.add_argument("--output", required=True, help="output JSONL with the assistant turn appended")
    p.add_argument("--filter", default=None, help="optional 'module:function' keep(record, completion) -> bool")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-samples", type=int, default=1,
                   help="completions per prompt; with sampling, keep every one that passes the filter (deduplicated)")
    p.add_argument("--temperature", type=float, default=0.0, help="0 = greedy decoding")
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--load-in-4bit", action="store_true", help="4-bit NF4 teacher (needs CUDA + bitsandbytes)")
    p.add_argument("--limit", type=int, default=None, help="only process the first N prompts (debugging)")
    p.add_argument("--stats", default=None, help="where to write a small JSON summary (default: <output>.stats.json)")
    return p.parse_args(argv)


@torch.no_grad()
def generate_batch(model, tokenizer, batch: list[dict], args) -> list[list[str]]:
    texts = [prompt_text(tokenizer, r["messages"]) for r in batch]
    enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    sample = args.temperature > 0
    gen = model.generate(
        **enc,
        max_new_tokens=args.max_new_tokens,
        do_sample=sample,
        temperature=args.temperature if sample else None,
        top_p=args.top_p if sample else None,
        num_return_sequences=args.num_samples,
        pad_token_id=tokenizer.pad_token_id,
    )
    new_tokens = gen[:, enc["input_ids"].shape[1]:]
    decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
    n = args.num_samples
    return [decoded[i * n:(i + 1) * n] for i in range(len(batch))]


def run(args: argparse.Namespace) -> dict:
    keep = load_filter(args.filter)
    tokenizer = load_tokenizer(args.model, padding_side="left")  # left-pad for batched generation
    model = load_causal_lm(args.model, load_in_4bit=args.load_in_4bit)
    model.eval()

    records = list(iter_jsonl(args.input))[: args.limit]
    for r in records:
        if r["messages"] and r["messages"][-1]["role"] == "assistant":
            raise ValueError("prompt records must not already contain the assistant turn")

    stats = {"prompts": len(records), "generated": 0, "kept": 0, "prompts_with_a_kept_answer": 0}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as out:
        for start in range(0, len(records), args.batch_size):
            batch = records[start:start + args.batch_size]
            for record, completions in zip(batch, generate_batch(model, tokenizer, batch, args)):
                kept_any = False
                for completion in dict.fromkeys(c.strip() for c in completions):  # dedupe, keep order
                    stats["generated"] += 1
                    if keep is not None and not keep(record, completion):
                        continue
                    out_rec = {**record, "messages": record["messages"] + [{"role": "assistant", "content": completion}]}
                    out.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                    stats["kept"] += 1
                    kept_any = True
                stats["prompts_with_a_kept_answer"] += kept_any
            print(f"[kd-generate] {min(start + args.batch_size, len(records))}/{len(records)} prompts, "
                  f"kept {stats['kept']}/{stats['generated']}", flush=True)

    stats["keep_rate"] = stats["kept"] / max(stats["generated"], 1)
    Path(args.stats or f"{args.output}.stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def main(argv=None) -> None:
    print(json.dumps(run(parse_args(argv)), indent=2))


if __name__ == "__main__":
    main()
