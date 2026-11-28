"""The whole case study on CPU with a tiny random model.

This proves the four folders fit together (formats, CLIs, file layouts). It says nothing about
quality: the tiny model emits noise, so every accuracy here is ~0. Real numbers come from the T4 notebooks.
"""
import json
import shutil
import subprocess
import sys

import pytest

pytest.importorskip("torch")
pytest.importorskip("lora_lab")
pytest.importorskip("kd_lab")

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def run(*args: str, cwd=None, env=None) -> None:
    subprocess.run([sys.executable, "-m", *args], check=True, cwd=cwd, env=env)


@pytest.mark.slow
def test_full_pipeline_on_cpu(spider_dir, tmp_path):
    import os

    env = {**os.environ, "SPIDER_DIR": str(spider_dir)}
    data, runs, outs = tmp_path / "data", tmp_path / "runs", tmp_path / "outputs"

    # 1. data
    run("sql_case.data", "--out", str(data), "--spider-dir", str(spider_dir), env=env)

    # 2. plain SFT on gold SQL (fine-tuning/)
    from lora_lab.config import load_config
    from lora_lab.train import train
    cfg = load_config(None, model_name=TINY, train_file=str(data / "sft_gold.jsonl"), output_dir=str(outs / "sft"),
                      max_steps=2, quantization="none", lora_r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"],
                      per_device_train_batch_size=2, gradient_checkpointing=False, max_length=512)
    sft_summary = train(cfg)
    assert (outs / "sft" / "adapter").exists()

    # 3. sequence-level KD: teacher answers, filtered by execution (distillation/ + our filter)
    run("kd_lab.generate_teacher_data", "--model", TINY, "--input", str(data / "prompts_train.jsonl"),
        "--output", str(data / "seq_kd.jsonl"), "--filter", "sql_case.filters:keep_if_correct",
        "--max-new-tokens", "16", "--batch-size", "2", env=env)
    stats = json.loads((data / "seq_kd.jsonl.stats.json").read_text())
    assert stats["prompts"] == 4 and stats["kept"] <= stats["generated"]

    # 4. logit-level KD: cache teacher top-k on the gold completions, then train the student
    run("kd_lab.cache_teacher_logits", "--model", TINY, "--input", str(data / "sft_gold.jsonl"),
        "--output-dir", str(data / "teacher_cache"), "--top-k", "5", "--max-length", "512", env=env)
    run("kd_lab.train_kd", "--student", TINY, "--data", str(data / "sft_gold.jsonl"),
        "--cache-dir", str(data / "teacher_cache"), "--output-dir", str(outs / "logit_kd"), "--max-steps", "2",
        "--batch-size", "2", "--grad-accum", "1", "--lora-r", "4", "--lora-alpha", "8",
        "--target-modules", "q_proj,v_proj", env=env)
    kd_summary = json.loads((outs / "logit_kd" / "train_summary.json").read_text())
    assert kd_summary["params_trainable"] > 0 and kd_summary["steps"] == 2

    # 5. inference with base and both adapters, scoring, and the results table
    for name, adapter, summary_src in [("base", None, None), ("sft", outs / "sft" / "adapter", outs / "sft" / "run_summary.json"),
                                       ("logit_kd", outs / "logit_kd" / "adapter", outs / "logit_kd" / "train_summary.json")]:
        args = ["sql_case.infer", "--model", TINY, "--data", str(data / "eval_dev.jsonl"), "--out", str(runs / name),
                "--dtype", "float32", "--max-new-tokens", "16", "--batch-size", "2"]
        if adapter:
            args += ["--adapter", str(adapter)]
        run(*args, env=env)
        run("llm_evals.cli", "sql", str(runs / name / "predictions.jsonl"), "--out", str(runs / name),
            "--spider-dir", str(spider_dir), "--name", name, env=env)
        if summary_src:
            shutil.copy(summary_src, runs / name / "train_summary.json")

    run("sql_case.results", str(runs / "base"), str(runs / "sft"), str(runs / "logit_kd"),
        "--compare-to", str(runs / "base"), "--out", str(tmp_path / "RESULTS.md"), env=env)
    table = (tmp_path / "RESULTS.md").read_text()
    assert "| sft |" in table and "| logit_kd |" in table and "McNemar" in table
    assert sft_summary["params_trainable"] > 0
