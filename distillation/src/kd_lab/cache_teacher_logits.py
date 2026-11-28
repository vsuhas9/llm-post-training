"""Cache the teacher's top-k log-probs for logit-level KD.

Holding a 4-bit 7B teacher and a training student in memory together doesn't
fit a 16 GB T4 comfortably, and re-running the teacher every epoch is wasted
compute. So we run the teacher once, teacher-forced over each training
example (prompt + target completion), and keep only what the loss needs: for
every completion token, the teacher's top-k token ids and their log-probs.

Log-probs are computed over the *real* vocabulary (padded logit columns are
sliced off first, see kd_lab.vocab) at temperature 1. Temperature is applied
later, in the loss.

The input is the same JSONL the student trains on, with assistant turns
included. Usually it's either the gold data, or the output of
kd-generate (sequence-level KD data), which combines both kinds of KD.

Example:
    kd-cache --model Qwen/Qwen2.5-Coder-7B-Instruct --load-in-4bit \
        --input data/train.jsonl --output-dir cache/teacher_top20 --top-k 20 --max-length 1024
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from .cache import CachedExample, ShardWriter, tokenizer_fingerprint
from .data import build_example, collate, iter_jsonl, pad_token_id
from .models import load_causal_lm, load_tokenizer
from .vocab import align_vocab, real_vocab_size


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="teacher model name or path")
    p.add_argument("--input", required=True, help="training JSONL with assistant turns")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--shard-size", type=int, default=2000, help="examples per shard file")
    p.add_argument("--vocab-size", type=int, default=None,
                   help="real vocabulary size; default len(tokenizer). Logit columns beyond it are dropped.")
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args(argv)


@torch.no_grad()
def topk_for_batch(model, batch, examples, vocab_size: int, k: int) -> list[CachedExample]:
    device = model.device
    logits = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device)).logits
    out = []
    for b, ex in enumerate(examples):
        n = len(ex.input_ids)
        # positions prompt_len-1 .. n-2 predict completion tokens prompt_len .. n-1
        pos = logits[b, ex.prompt_len - 1 : n - 1]
        logp = F.log_softmax(align_vocab(pos, vocab_size).float(), dim=-1)  # one example at a time keeps memory bounded
        vals, ids = logp.topk(k, dim=-1)
        out.append(CachedExample(
            input_ids=np.asarray(ex.input_ids, dtype=np.int32),
            prompt_len=ex.prompt_len,
            topk_ids=ids.to(torch.int32).cpu().numpy(),
            topk_logprobs=vals.to(torch.float16).cpu().numpy(),
        ))
    return out


def run(args: argparse.Namespace) -> dict:
    tokenizer = load_tokenizer(args.model, padding_side="right")
    vocab_size = args.vocab_size or real_vocab_size(tokenizer)
    if args.top_k > vocab_size:
        raise ValueError("--top-k is larger than the vocabulary")
    model = load_causal_lm(args.model, load_in_4bit=args.load_in_4bit)
    model.eval()

    writer = ShardWriter(args.output_dir, args.shard_size, meta={
        "teacher": args.model,
        "top_k": args.top_k,
        "vocab_size": vocab_size,
        "teacher_logit_columns": model.config.vocab_size,
        "temperature": 1.0,
        "max_length": args.max_length,
        "tokenizer_fingerprint": tokenizer_fingerprint(tokenizer),
        "source": str(args.input),
    })

    records = list(iter_jsonl(args.input))[: args.limit]
    examples = [build_example(tokenizer, r["messages"], args.max_length) for r in records]
    pad = pad_token_id(tokenizer)
    t0, n_tokens = time.time(), 0
    for start in range(0, len(examples), args.batch_size):
        chunk = examples[start:start + args.batch_size]
        for cached in topk_for_batch(model, collate(chunk, pad), chunk, vocab_size, args.top_k):
            writer.add(cached)
            n_tokens += cached.topk_ids.shape[0]
        done = start + len(chunk)
        if done % (args.batch_size * 50) < args.batch_size or done == len(examples):
            print(f"[kd-cache] {done}/{len(examples)} examples, {n_tokens} tokens, {time.time() - t0:.0f}s", flush=True)

    writer.meta["completion_tokens"] = n_tokens
    return writer.close()


def main(argv=None) -> None:
    m = run(parse_args(argv))
    print(json.dumps({k: v for k, v in m.items() if k != "shards"}, indent=2))


if __name__ == "__main__":
    main()
