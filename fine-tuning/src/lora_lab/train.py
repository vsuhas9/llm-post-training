"""LoRA / QLoRA supervised fine-tuning with transformers + peft.

On a CUDA GPU (e.g. a T4) the base model is loaded in 4-bit NF4 and trained with LoRA
adapters on top (QLoRA). On CPU it falls back to plain LoRA in fp32, which is only
meant for smoke tests.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

from .config import SFTConfig
from .data import DataCollator, SFTDataset, ensure_chat_template, load_jsonl
from .lora import count_parameters

__all__ = ["load_model_and_tokenizer", "train", "merge_adapter"]


def _use_4bit(cfg: SFTConfig) -> bool:
    if cfg.quantization == "4bit":
        if not torch.cuda.is_available():
            raise RuntimeError("quantization='4bit' needs a CUDA GPU; use 'none' on CPU")
        return True
    if cfg.quantization == "none":
        return False
    return torch.cuda.is_available()


def _warmup_kwargs(ratio: float) -> dict:
    # transformers 5 folded warmup_ratio into warmup_steps (a float in [0, 1) is a ratio);
    # 4.x still has a separate warmup_ratio argument.
    import inspect

    params = inspect.signature(TrainingArguments.__init__).parameters
    return {"warmup_ratio": ratio} if "warmup_ratio" in params else {"warmup_steps": ratio}


def _fp16_ok() -> bool:
    # T4 (compute capability 7.5) has fp16 tensor cores but no bf16.
    return torch.cuda.is_available()


def load_model_and_tokenizer(cfg: SFTConfig):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    ensure_chat_template(tokenizer)

    kwargs = {}
    if _use_4bit(cfg):
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,  # not bf16: T4 doesn't support it
        )
        kwargs["device_map"] = {"": 0}
        kwargs["dtype"] = torch.float16
    elif torch.cuda.is_available():
        kwargs["dtype"] = torch.float16
        kwargs["device_map"] = {"": 0}
    else:
        kwargs["dtype"] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, attn_implementation="sdpa", **kwargs)
    model.config.use_cache = False  # incompatible with gradient checkpointing during training

    if "quantization_config" in kwargs:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg.gradient_checkpointing)
    elif cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    if torch.cuda.is_available():
        # Keep trainable adapter weights in fp32 so fp16 mixed precision (GradScaler) works.
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    return model, tokenizer


def train(cfg: SFTConfig) -> dict:
    """Run one SFT job. Returns a summary dict (also written to output_dir/run_summary.json)."""
    set_seed(cfg.seed)
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_model_and_tokenizer(cfg)
    train_ds = SFTDataset(load_jsonl(cfg.train_file), tokenizer, max_length=cfg.max_length)
    eval_ds = SFTDataset(load_jsonl(cfg.eval_file), tokenizer, max_length=cfg.max_length) if cfg.eval_file else None
    if len(train_ds) == 0:
        raise ValueError("No usable training examples (check max_length and the assistant turns)")

    args = TrainingArguments(
        output_dir=str(out),
        num_train_epochs=cfg.num_train_epochs,
        max_steps=cfg.max_steps,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type=cfg.lr_scheduler_type,
        **_warmup_kwargs(cfg.warmup_ratio),
        weight_decay=cfg.weight_decay,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        save_total_limit=2,
        eval_strategy="epoch" if eval_ds is not None else "no",
        fp16=_fp16_ok(),
        bf16=False,
        # gradient checkpointing is enabled on the model itself in load_model_and_tokenizer()
        optim="paged_adamw_8bit" if _use_4bit(cfg) else "adamw_torch",
        report_to=cfg.report_to,
        seed=cfg.seed,
        remove_unused_columns=False,
        use_cpu=not torch.cuda.is_available(),
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=DataCollator(pad_token_id=tokenizer.pad_token_id),
    )

    start = time.time()
    result = trainer.train()
    wall = time.time() - start

    adapter_dir = out / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    summary = {
        "model_name": cfg.model_name,
        "quantization": "4bit" if _use_4bit(cfg) else "none",
        "lora_r": cfg.lora_r,
        "lora_alpha": cfg.lora_alpha,
        "train_examples": len(train_ds),
        "dropped_examples": train_ds.dropped,
        "train_loss": float(result.training_loss),
        "global_steps": int(result.global_step),
        "wall_time_s": round(wall, 2),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
        **{f"params_{k}": v for k, v in count_parameters(model).items()},
        "adapter_dir": str(adapter_dir),
    }
    if eval_ds is not None:
        summary["eval_loss"] = float(trainer.evaluate()["eval_loss"])

    if cfg.merge_after_training:
        if _use_4bit(cfg):
            summary["merged_dir"] = None
            summary["merge_note"] = "Skipped: reload the base model in fp16 and run merge_adapter() instead."
        else:
            summary["merged_dir"] = str(merge_adapter(cfg.model_name, adapter_dir, out / "merged"))

    (out / "run_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def merge_adapter(base_model: str, adapter_dir: str | Path, output_dir: str | Path) -> Path:
    """Load the base model in full precision, apply the adapter, merge it into the weights and save."""
    from peft import PeftModel

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    base = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype)
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    output_dir = Path(output_dir)
    merged.save_pretrained(output_dir)
    AutoTokenizer.from_pretrained(str(adapter_dir)).save_pretrained(output_dir)
    return output_dir
