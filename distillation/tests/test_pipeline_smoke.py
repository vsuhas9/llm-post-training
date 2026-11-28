"""End-to-end CPU smoke test with a tiny random model as both teacher and student.

It checks the plumbing (generate -> cache -> train), not model quality.
It downloads ~4 MB from the Hugging Face Hub the first time.
"""
import json

import numpy as np
import pytest

from kd_lab import cache_teacher_logits, generate_teacher_data, train_kd
from kd_lab.cache import TeacherCache
from kd_lab.data import build_example, collate, write_jsonl
from kd_lab.models import load_tokenizer

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def keep_short(record: dict, completion: str) -> bool:
    """Filter used by the test: keep completions under a length budget given in the record."""
    return len(completion) <= record["meta"]["max_chars"]


def drop_all(record: dict, completion: str) -> bool:
    return False


@pytest.fixture(scope="module")
def train_file(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    recs = [
        {"messages": [{"role": "user", "content": f"Question {i}: list all users"},
                      {"role": "assistant", "content": f"SELECT * FROM users WHERE id = {i};"}]}
        for i in range(6)
    ]
    path = d / "train.jsonl"
    write_jsonl(path, recs)
    return path


def test_collate_target_mask_marks_exactly_the_completion_tokens():
    tok = load_tokenizer(TINY)
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "SELECT 1;"}]
    a = build_example(tok, msgs, 256)
    b = build_example(tok, [msgs[0], {"role": "assistant", "content": "SELECT name FROM t WHERE x > 3;"}], 256)
    batch = collate([a, b], pad_id=0)
    for row, ex in zip(batch["target_mask"], [a, b]):
        assert int(row.sum()) == ex.num_completion_tokens
        assert not row[: ex.prompt_len - 1].any()


def test_generate_with_filter(tmp_path):
    prompts = tmp_path / "prompts.jsonl"
    write_jsonl(prompts, [{"messages": [{"role": "user", "content": f"q{i}"}], "meta": {"max_chars": 10_000}}
                          for i in range(3)])
    out = tmp_path / "gen.jsonl"
    stats = generate_teacher_data.run(generate_teacher_data.parse_args([
        "--model", TINY, "--input", str(prompts), "--output", str(out),
        "--filter", "test_pipeline_smoke:keep_short", "--max-new-tokens", "4", "--batch-size", "2",
    ]))
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert stats["prompts"] == 3 and stats["kept"] == len(rows) == 3
    assert all(r["messages"][-1]["role"] == "assistant" and r["meta"]["max_chars"] == 10_000 for r in rows)

    out2 = tmp_path / "none.jsonl"
    stats2 = generate_teacher_data.run(generate_teacher_data.parse_args([
        "--model", TINY, "--input", str(prompts), "--output", str(out2),
        "--filter", "test_pipeline_smoke:drop_all", "--max-new-tokens", "2",
    ]))
    assert stats2["kept"] == 0 and out2.read_text() == ""


def test_cache_then_train(tmp_path, train_file):
    cache_dir = tmp_path / "cache"
    manifest = cache_teacher_logits.run(cache_teacher_logits.parse_args([
        "--model", TINY, "--input", str(train_file), "--output-dir", str(cache_dir),
        "--top-k", "8", "--max-length", "128", "--batch-size", "2", "--shard-size", "4",
    ]))
    assert manifest["num_examples"] == 6 and len(manifest["shards"]) == 2
    assert manifest["vocab_size"] == 32000 and manifest["completion_tokens"] > 0

    cache = TeacherCache(cache_dir)
    ex = cache[5]
    assert ex.topk_ids.shape == (len(ex.input_ids) - ex.prompt_len, 8)
    assert np.all(np.diff(ex.topk_logprobs.astype(np.float32), axis=1) <= 1e-3)  # sorted descending
    assert ex.topk_ids.max() < 32000

    out = tmp_path / "run"
    summary = train_kd.run(train_kd.parse_args([
        "--student", TINY, "--data", str(train_file), "--cache-dir", str(cache_dir), "--output-dir", str(out),
        "--max-steps", "3", "--batch-size", "2", "--grad-accum", "1", "--lora-r", "4",
        "--log-every", "1", "--alpha", "0.5", "--temperature", "2.0",
    ]))
    assert summary["steps"] == 3 and len(summary["history"]) == 3
    assert all(np.isfinite(h["loss"]) and h["kd"] >= 0 for h in summary["history"])
    assert (out / "adapter" / "adapter_config.json").exists()


def test_train_refuses_mismatched_data(tmp_path, train_file):
    cache_dir = tmp_path / "cache"
    cache_teacher_logits.run(cache_teacher_logits.parse_args([
        "--model", TINY, "--input", str(train_file), "--output-dir", str(cache_dir), "--max-length", "128",
    ]))
    other = tmp_path / "other.jsonl"
    write_jsonl(other, [{"messages": [{"role": "user", "content": "different"},
                                      {"role": "assistant", "content": "SELECT 2;"}]}] * 6)
    with pytest.raises(ValueError, match="differ"):
        train_kd.run(train_kd.parse_args([
            "--student", TINY, "--data", str(other), "--cache-dir", str(cache_dir),
            "--output-dir", str(tmp_path / "x"), "--max-steps", "1",
        ]))
