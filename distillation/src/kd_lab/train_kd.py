"""Train a LoRA student on cross-entropy + distillation from a cached teacher.

    loss = alpha * CE(ground-truth tokens) + (1 - alpha) * KD(teacher top-k)

This is a short, explicit PyTorch loop rather than a Trainer subclass, so every
step of the objective is visible. fp16 autocast + GradScaler on CUDA (T4 has no
bf16), and float32 on CPU.

The training JSONL must be the exact file the cache was built from, in the same
order. Each example's token ids are checked against the cache.

Example (T4):
    kd-train --student Qwen/Qwen2.5-Coder-0.5B-Instruct \
        --data data/train.jsonl --cache-dir cache/teacher_top20 \
        --output-dir runs/student_kd --alpha 0.5 --temperature 1.0 \
        --lora-r 16 --batch-size 4 --grad-accum 4 --epochs 2 --lr 2e-4
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from .cache import TeacherCache, tokenizer_fingerprint
from .data import TokenizedExample, build_example, collate, iter_jsonl, pad_token_id
from .losses import combined_loss, sparse_topk_kd_loss, token_cross_entropy
from .models import load_causal_lm, load_tokenizer
from .vocab import align_vocab


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--student", required=True)
    p.add_argument("--data", required=True, help="the same training JSONL the cache was built from")
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--output-dir", required=True)
    # objective
    p.add_argument("--alpha", type=float, default=0.5, help="weight on CE; 1-alpha on KD")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--kd-variant", choices=["renorm", "rest"], default="renorm")
    p.add_argument("--direction", choices=["forward", "reverse"], default="forward")
    # LoRA
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--target-modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    p.add_argument("--load-in-4bit", action="store_true", help="QLoRA student (CUDA only)")
    # optimisation
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=None, help="optimizer steps; overrides --epochs")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--max-length", type=int, default=None, help="default: the cache's max_length")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args(argv)


def _check_cache(cache: TeacherCache, tokenizer, examples: list[TokenizedExample], records_n: int) -> None:
    if len(cache) != records_n:
        raise ValueError(f"cache has {len(cache)} examples but --data has {records_n}; build the cache from this file")
    if cache.manifest.get("tokenizer_fingerprint") != tokenizer_fingerprint(tokenizer):
        raise ValueError("the cache was built with a different tokenizer or chat template than the student's")
    for i, ex in enumerate(examples):
        c = cache[i]
        if c.prompt_len != ex.prompt_len or not np.array_equal(c.input_ids, np.asarray(ex.input_ids, dtype=np.int32)):
            raise ValueError(f"example {i}: tokens differ from the cache (different file order or max_length?)")


def kd_batch_targets(cache: TeacherCache, idxs: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Concatenate cached rows in the same order as logits[:, :-1][target_mask]."""
    ids = np.concatenate([cache[i].topk_ids for i in idxs])
    lps = np.concatenate([cache[i].topk_logprobs for i in idxs])
    return torch.from_numpy(ids.astype(np.int64)), torch.from_numpy(lps.astype(np.float32))


def run(args: argparse.Namespace) -> dict:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    cache = TeacherCache(args.cache_dir)
    max_length = args.max_length or cache.manifest["max_length"]
    vocab_size = cache.vocab_size

    tokenizer = load_tokenizer(args.student, padding_side="right")
    records = list(iter_jsonl(args.data))[: args.limit]
    examples = [build_example(tokenizer, r["messages"], max_length) for r in records]
    if args.limit is None:
        _check_cache(cache, tokenizer, examples, len(records))
    else:  # partial run: still check the examples we use
        for i, ex in enumerate(examples):
            if not np.array_equal(cache[i].input_ids, np.asarray(ex.input_ids, dtype=np.int32)):
                raise ValueError(f"example {i}: tokens differ from the cache")

    model = load_causal_lm(args.student, load_in_4bit=args.load_in_4bit)
    if model.config.vocab_size < vocab_size:
        raise ValueError(f"student head ({model.config.vocab_size}) is smaller than the cache vocab ({vocab_size})")
    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=[m.strip() for m in args.target_modules.split(",") if m.strip()],
        task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()
    device = next(model.parameters()).device
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(examples) / (args.batch_size * args.grad_accum))
    total_steps = args.max_steps or max(1, math.ceil(steps_per_epoch * args.epochs))
    warmup = int(total_steps * args.warmup_ratio)
    def lr_lambda(s: int) -> float:  # linear warmup, then cosine decay to 0
        if s < warmup:
            return (s + 1) / warmup
        progress = (s - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    pad = pad_token_id(tokenizer)
    order: list[int] = []
    history: list[dict] = []
    model.train()
    step, micro, t0 = 0, 0, time.time()
    running = {"loss": 0.0, "ce": 0.0, "kd": 0.0, "n": 0}
    while step < total_steps:
        if not order:
            order = list(range(len(examples)))
            random.shuffle(order)
        idxs, order = order[: args.batch_size], order[args.batch_size:]
        batch = collate([examples[i] for i in idxs], pad)
        t_ids, t_lps = kd_batch_targets(cache, idxs)

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(input_ids=batch["input_ids"].to(device),
                           attention_mask=batch["attention_mask"].to(device)).logits
        mask = batch["target_mask"].to(device)
        s_logits = align_vocab(logits[:, :-1][mask], vocab_size)  # (N, V) completion positions only
        targets = batch["input_ids"][:, 1:].to(device)[mask]
        if s_logits.shape[0] != t_ids.shape[0]:
            raise RuntimeError("student positions and cached teacher rows are misaligned")

        ce = token_cross_entropy(s_logits, targets)
        kd = sparse_topk_kd_loss(s_logits, t_ids.to(device), t_lps.to(device),
                                 temperature=args.temperature, direction=args.direction, variant=args.kd_variant)
        loss = combined_loss(ce, kd, args.alpha)
        scaler.scale(loss / args.grad_accum).backward()
        running["loss"] += loss.item(); running["ce"] += ce.item(); running["kd"] += kd.item(); running["n"] += 1
        micro += 1

        if micro % args.grad_accum == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            if step % args.log_every == 0 or step == total_steps:
                n = running["n"]
                row = {"step": step, "loss": running["loss"] / n, "ce": running["ce"] / n, "kd": running["kd"] / n,
                       "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0, 1)}
                history.append(row)
                print("[kd-train] " + json.dumps(row), flush=True)
                running = {"loss": 0.0, "ce": 0.0, "kd": 0.0, "n": 0}

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out / "adapter")
    tokenizer.save_pretrained(out / "adapter")
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    summary = {"args": vars(args), "steps": step, "history": history, "teacher": cache.manifest.get("teacher"),
               # same keys as lora_lab's run_summary.json, so results tables can read either
               "model_name": args.student, "params_trainable": n_trainable, "params_total": n_total,
               "wall_time_s": round(time.time() - t0, 1),
               "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None}
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv=None) -> None:
    s = run(parse_args(argv))
    print(json.dumps({"steps": s["steps"], "final": s["history"][-1] if s["history"] else None}, indent=2))


if __name__ == "__main__":
    main()
