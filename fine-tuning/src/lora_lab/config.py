"""Training config: one dataclass, loadable from YAML, overridable from the CLI."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml

__all__ = ["SFTConfig", "load_config"]


@dataclass
class SFTConfig:
    # model
    model_name: str = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
    quantization: str = "auto"  # "4bit" (QLoRA), "none" (plain LoRA), or "auto": 4bit if CUDA is available
    # LoRA
    lora_r: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    # data
    train_file: str = "examples/toy_sft.jsonl"
    eval_file: str | None = None
    max_length: int = 1024
    # optimisation
    output_dir: str = "outputs/sft"
    num_train_epochs: float = 1.0
    max_steps: int = -1  # > 0 overrides epochs (handy for smoke tests)
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    gradient_checkpointing: bool = True
    logging_steps: int = 10
    save_steps: int = 500
    seed: int = 42
    # output
    merge_after_training: bool = False  # also write a merged full model (not possible from 4-bit weights)
    report_to: str = "none"

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(path: str | Path | None = None, **overrides) -> SFTConfig:
    data = {}
    if path:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    known = {f.name for f in fields(SFTConfig)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    data.update({k: v for k, v in overrides.items() if v is not None})
    return SFTConfig(**data)
