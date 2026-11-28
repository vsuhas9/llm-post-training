"""lora_lab: LoRA from scratch, plus LoRA/QLoRA SFT for small LLMs on a single T4."""
from .config import SFTConfig, load_config
from .data import DataCollator, SFTDataset, build_example, load_jsonl
from .lora import LoRALinear, count_parameters, inject_lora, merge_lora, unmerge_lora

__all__ = [
    "LoRALinear", "inject_lora", "merge_lora", "unmerge_lora", "count_parameters",
    "SFTConfig", "load_config", "load_jsonl", "build_example", "SFTDataset", "DataCollator",
]
__version__ = "0.1.0"
