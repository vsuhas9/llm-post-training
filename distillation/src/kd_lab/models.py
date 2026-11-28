"""Model loading with T4-friendly defaults.

T4 GPUs (Colab / Kaggle free tier) have 16 GB, support fp16 but not bf16, and
can't run FlashAttention 2. So:
  * the teacher (7B) loads in 4-bit NF4 via bitsandbytes, ~5 GB
  * compute dtype is float16 on CUDA, float32 on CPU
  * attention uses PyTorch SDPA ("sdpa"), which works on T4
"""
from __future__ import annotations

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

_V5 = int(transformers.__version__.split(".")[0]) >= 5


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def default_dtype(device: str) -> torch.dtype:
    return torch.float16 if device.startswith("cuda") else torch.float32


def load_tokenizer(name: str, padding_side: str = "right"):
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = padding_side
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_causal_lm(
    name: str,
    *,
    load_in_4bit: bool = False,
    device: str | None = None,
    dtype: torch.dtype | None = None,
):
    device = device or default_device()
    dtype = dtype or default_dtype(device)
    kwargs: dict = {("dtype" if _V5 else "torch_dtype"): dtype, "attn_implementation": "sdpa"}
    if load_in_4bit:
        if not device.startswith("cuda"):
            raise ValueError("4-bit loading needs a CUDA GPU (bitsandbytes)")
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    if not load_in_4bit:
        model.to(device)
    return model
