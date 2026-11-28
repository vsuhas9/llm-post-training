"""Completion-only loss: only assistant tokens may carry labels."""
from __future__ import annotations

import pytest
from transformers import AutoTokenizer

from lora_lab.data import FALLBACK_CHAT_TEMPLATE, IGNORE_INDEX, DataCollator, SFTDataset, build_example, ensure_chat_template

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"

CONVO = [
    {"role": "system", "content": "You translate questions into SQL."},
    {"role": "user", "content": "How many singers are there?"},
    {"role": "assistant", "content": "SELECT count(*) FROM singer;"},
    {"role": "user", "content": "And stadiums?"},
    {"role": "assistant", "content": "SELECT count(*) FROM stadium;"},
]


@pytest.fixture(params=["model_template", "fallback_template"])
def tokenizer(request):
    tok = AutoTokenizer.from_pretrained(TINY)
    if request.param == "fallback_template":
        tok.chat_template = FALLBACK_CHAT_TEMPLATE
    ensure_chat_template(tok)
    return tok


def _labelled_text(tok, ex):
    return tok.decode([t for t, l in zip(ex["input_ids"], ex["labels"]) if l != IGNORE_INDEX])


def test_only_assistant_tokens_are_labelled(tokenizer):
    ex = build_example(tokenizer, CONVO)
    labelled = _labelled_text(tokenizer, ex)
    assert "SELECT count(*) FROM singer;" in labelled
    assert "SELECT count(*) FROM stadium;" in labelled
    for prompt_text in ["How many singers", "And stadiums", "translate questions"]:
        assert prompt_text not in labelled
    # labels are either ignored or equal to the input token at that position
    assert all(l in (IGNORE_INDEX, t) for t, l in zip(ex["input_ids"], ex["labels"]))


def test_truncated_examples_are_dropped(tokenizer):
    long_prompt = [{"role": "user", "content": "word " * 400}, {"role": "assistant", "content": "SELECT 1;"}]
    ds = SFTDataset([{"messages": long_prompt}, {"messages": CONVO}], tokenizer, max_length=64)
    assert len(ds) == 1 and ds.dropped == 1


def test_collator_pads_labels_with_ignore_index(tokenizer):
    a = build_example(tokenizer, CONVO)
    b = build_example(tokenizer, CONVO[:3])
    batch = DataCollator(pad_token_id=tokenizer.pad_token_id)([a, b])
    assert batch["input_ids"].shape == batch["labels"].shape
    short = len(b["input_ids"])
    assert (batch["labels"][1, short:] == IGNORE_INDEX).all()
    assert (batch["attention_mask"][1, short:] == 0).all()
