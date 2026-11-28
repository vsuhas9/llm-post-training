"""LoRA from scratch, in plain PyTorch.

LoRA (Hu et al., 2021) freezes a pretrained weight matrix W (out x in) and learns a
low-rank update instead of changing W directly:

    h = W x + (alpha / r) * B A x

    A: (r x in)   initialised randomly (Kaiming-uniform, as in the reference implementation)
    B: (out x r)  initialised to zero, so at step 0 the model is exactly the pretrained one

Only A and B are trained. For a 4096x4096 layer with r=16 that's 131k parameters
instead of 16.8M. After training, the update can be folded back into W
(W' = W + (alpha/r) * B A) so inference costs nothing extra.
"""
from __future__ import annotations

import math

import torch
from torch import nn

__all__ = ["LoRALinear", "inject_lora", "merge_lora", "unmerge_lora", "count_parameters"]


class LoRALinear(nn.Module):
    """Wraps an existing nn.Linear with a trainable low-rank update."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.0) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError("LoRA rank r must be positive")
        self.base = base
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.merged = False

        # The pretrained weights stay frozen.
        for p in self.base.parameters():
            p.requires_grad_(False)

        dev, dtype = base.weight.device, base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=dtype))
        # Same init as the paper's reference code (and PEFT): A ~ Kaiming-uniform, B = 0.
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def delta_weight(self) -> torch.Tensor:
        """The full-rank update this adapter represents: (alpha/r) * B @ A."""
        return (self.lora_B @ self.lora_A) * self.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.merged:  # update already folded into base.weight
            return out
        # x @ A^T @ B^T is the cheap way to compute B A x: never materialise the (out x in) matrix.
        return out + (self.dropout(x) @ self.lora_A.T @ self.lora_B.T) * self.scaling

    @torch.no_grad()
    def merge(self) -> None:
        if not self.merged:
            self.base.weight += self.delta_weight().to(self.base.weight.dtype)
            self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if self.merged:
            self.base.weight -= self.delta_weight().to(self.base.weight.dtype)
            self.merged = False

    def extra_repr(self) -> str:
        return f"r={self.r}, alpha={self.alpha}, merged={self.merged}"


def inject_lora(
    model: nn.Module,
    target_modules: list[str] | tuple[str, ...],
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
) -> list[str]:
    """Replace every nn.Linear whose name ends with one of `target_modules`
    (e.g. "q_proj", "v_proj") with a LoRALinear, and freeze everything else.

    Returns the dotted names of the wrapped layers.
    """
    for p in model.parameters():
        p.requires_grad_(False)

    wrapped = []
    # Collect first, then replace: mutating modules while iterating named_modules() is unsafe.
    targets = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and name.split(".")[-1] in target_modules
    ]
    for name, module in targets:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, LoRALinear(module, r=r, alpha=alpha, dropout=dropout))
        wrapped.append(name)
    if not wrapped:
        raise ValueError(f"No nn.Linear layers matched target_modules={list(target_modules)}")
    return wrapped


def _lora_layers(model: nn.Module):
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


def merge_lora(model: nn.Module) -> None:
    """Fold every adapter into its base weight (for fast inference / export)."""
    for layer in _lora_layers(model):
        layer.merge()


def unmerge_lora(model: nn.Module) -> None:
    """Undo merge_lora, so training can continue."""
    for layer in _lora_layers(model):
        layer.unmerge()


def count_parameters(model: nn.Module) -> dict[str, float]:
    """Trainable vs total parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"trainable": trainable, "total": total, "trainable_pct": 100.0 * trainable / max(total, 1)}
