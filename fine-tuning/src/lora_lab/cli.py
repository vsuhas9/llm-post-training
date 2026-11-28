"""Command-line entry points.

    lora-lab-train --config configs/qwen_coder_0.5b_t4.yaml [--train-file ...] [--max-steps N]
    lora-lab-sweep --config configs/qwen_coder_0.5b_t4.yaml --ranks 8 16 64 [--out sweep.json]

(`python scripts/train_sft.py` and `python scripts/rank_sweep.py` do the same thing.)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config

__all__ = ["train_main", "sweep_main", "run_rank_sweep"]


def _common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", help="YAML config (see configs/)")
    p.add_argument("--model-name")
    p.add_argument("--train-file")
    p.add_argument("--eval-file")
    p.add_argument("--output-dir")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--quantization", choices=["auto", "4bit", "none"])


def _overrides(a: argparse.Namespace) -> dict:
    return {
        "model_name": a.model_name,
        "train_file": a.train_file,
        "eval_file": a.eval_file,
        "output_dir": a.output_dir,
        "max_steps": a.max_steps,
        "quantization": a.quantization,
    }


def train_main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description="LoRA / QLoRA supervised fine-tuning")
    _common_args(p)
    p.add_argument("--lora-r", type=int)
    p.add_argument("--merge", action="store_true", help="also save a merged full model")
    a = p.parse_args(argv)

    from .train import train  # heavy imports only when actually training

    cfg = load_config(a.config, **_overrides(a), lora_r=a.lora_r, merge_after_training=a.merge or None)
    summary = train(cfg)
    print(json.dumps(summary, indent=2))
    return summary


def run_rank_sweep(base_cfg, ranks: list[int], alpha_ratio: float | None = 2.0) -> list[dict]:
    """Train once per rank and collect the summaries.

    alpha is set to alpha_ratio * r so the effective scale (alpha/r) stays constant
    across ranks; pass alpha_ratio=None to keep the config's alpha fixed instead.
    """
    from dataclasses import replace

    from .train import train

    results = []
    for r in ranks:
        cfg = replace(
            base_cfg,
            lora_r=r,
            lora_alpha=base_cfg.lora_alpha if alpha_ratio is None else alpha_ratio * r,
            output_dir=str(Path(base_cfg.output_dir) / f"r{r}"),
        )
        s = train(cfg)
        results.append({
            "lora_r": r,
            "lora_alpha": cfg.lora_alpha,
            "trainable_params": s["params_trainable"],
            "trainable_pct": round(s["params_trainable_pct"], 4),
            "train_loss": s["train_loss"],
            "eval_loss": s.get("eval_loss"),
            "wall_time_s": s["wall_time_s"],
            "peak_gpu_mem_gb": s["peak_gpu_mem_gb"],
        })
    return results


def sweep_main(argv: list[str] | None = None) -> list[dict]:
    p = argparse.ArgumentParser(description="Train once per LoRA rank and compare")
    _common_args(p)
    p.add_argument("--ranks", type=int, nargs="+", default=[8, 16, 64])
    p.add_argument("--fixed-alpha", action="store_true", help="keep alpha constant instead of alpha = 2r")
    p.add_argument("--out", default=None, help="JSON file for the results (default: <output_dir>/rank_sweep.json)")
    a = p.parse_args(argv)

    cfg = load_config(a.config, **_overrides(a))
    results = run_rank_sweep(cfg, a.ranks, alpha_ratio=None if a.fixed_alpha else 2.0)
    out = Path(a.out or Path(cfg.output_dir) / "rank_sweep.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    print(f"\nwrote {out}")
    return results
