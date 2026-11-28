"""Generate SQL for the dev set with any model (base, LoRA adapter, or the 4-bit teacher).

Writes ``predictions.jsonl`` in the format ``llm-evals sql`` scores, and records generation
time per batch so the results table can report latency honestly.

    python -m sql_case.infer --model Qwen/Qwen2.5-Coder-0.5B-Instruct --data data/eval_dev.jsonl --out runs/base
    python -m sql_case.infer --model Qwen/Qwen2.5-Coder-0.5B-Instruct --adapter outputs/sft --out runs/sft
    python -m sql_case.infer --model Qwen/Qwen2.5-Coder-7B-Instruct --load-in-4bit --out runs/teacher
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from llm_evals.runner import read_jsonl, write_jsonl
from llm_evals.sql.normalize import extract_sql


def load_model(model_id: str, adapter: str | None = None, load_in_4bit: bool = False, dtype: str = "float16"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs: dict = {"dtype": getattr(torch, dtype)}
    if torch.cuda.is_available():
        kwargs["device_map"] = "auto"
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=getattr(torch, dtype))
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tok


def generate(model, tok, rows: list[dict], batch_size: int = 8, max_new_tokens: int = 256) -> tuple[list[str], float]:
    import torch

    outs: list[str] = []
    start = time.perf_counter()
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        texts = [tok.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True) for r in batch]
        enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        outs.extend(tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True))
        print(f"\r{min(i + batch_size, len(rows))}/{len(rows)}", end="", flush=True)
    print()
    return outs, time.perf_counter() - start


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", default=None, help="path to a LoRA adapter to apply on top of --model")
    p.add_argument("--data", default="data/eval_dev.jsonl")
    p.add_argument("--out", required=True)
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--dtype", default="float16", help="float16 on T4; bfloat16 on Ampere+")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--limit", type=int)
    a = p.parse_args()

    rows = read_jsonl(a.data)[: a.limit] if a.limit else read_jsonl(a.data)
    model, tok = load_model(a.model, a.adapter, a.load_in_4bit, a.dtype)
    responses, seconds = generate(model, tok, rows, a.batch_size, a.max_new_tokens)
    out = Path(a.out)
    write_jsonl(out / "predictions.jsonl", (
        {"id": r["id"], "db_id": r["db_id"], "question": r.get("question"), "gold_sql": r["gold_sql"],
         "response": resp, "pred_sql": extract_sql(resp)} for r, resp in zip(rows, responses)))
    meta = {"model": a.model, "adapter": a.adapter, "load_in_4bit": a.load_in_4bit, "n": len(rows),
            "seconds": round(seconds, 2), "seconds_per_query": round(seconds / max(len(rows), 1), 4),
            "batch_size": a.batch_size}
    (out / "generation.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
