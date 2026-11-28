"""End-to-end: a few real optimizer steps on CPU with a tiny model, then save, sweep and merge."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from lora_lab.cli import run_rank_sweep, train_main
from lora_lab.config import load_config

HERE = Path(__file__).resolve().parent.parent
TINY_CFG = HERE / "configs" / "tiny_cpu.yaml"
TOY = HERE / "examples" / "toy_sft.jsonl"


@pytest.fixture
def cfg(tmp_path):
    return load_config(TINY_CFG, train_file=str(TOY), output_dir=str(tmp_path / "run"))


def test_train_saves_adapter_and_summary(cfg):
    from lora_lab.train import train

    summary = train(replace(cfg, merge_after_training=True))
    out = Path(cfg.output_dir)
    assert (out / "adapter" / "adapter_config.json").exists()
    assert (out / "merged" / "config.json").exists()
    saved = json.loads((out / "run_summary.json").read_text())
    assert saved["global_steps"] == 3
    assert saved["train_examples"] == 6
    assert saved["params_trainable"] > 0 and saved["params_trainable"] < saved["params_total"]
    assert summary["train_loss"] == saved["train_loss"]


def test_cli_train(cfg, capsys):
    summary = train_main(["--config", str(TINY_CFG), "--train-file", str(TOY),
                          "--output-dir", cfg.output_dir, "--max-steps", "2"])
    assert summary["global_steps"] == 2


def test_rank_sweep_records_each_rank(cfg):
    results = run_rank_sweep(replace(cfg, max_steps=2), ranks=[2, 4])
    assert [r["lora_r"] for r in results] == [2, 4]
    assert [r["lora_alpha"] for r in results] == [4.0, 8.0]  # alpha = 2r keeps alpha/r constant
    assert results[0]["trainable_params"] * 2 == results[1]["trainable_params"]
    for r in results:
        assert r["train_loss"] > 0 and r["wall_time_s"] >= 0


def test_unknown_config_key_is_rejected(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("lora_rank: 8\n")
    with pytest.raises(ValueError, match="lora_rank"):
        load_config(bad)
