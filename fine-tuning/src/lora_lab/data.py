"""Chat-format SFT data with completion-only loss.

Input is JSONL, one conversation per line:

    {"messages": [
        {"role": "system", "content": "You write SQLite queries."},
        {"role": "user", "content": "How many singers are there?"},
        {"role": "assistant", "content": "SELECT count(*) FROM singer;"}
    ]}

The conversation is rendered with the tokenizer's chat template and tokenized once.
Labels are -100 (ignored by the loss) everywhere except the assistant turns, so the
model is trained to produce answers, not to reproduce the prompt.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

__all__ = ["load_jsonl", "build_example", "SFTDataset", "DataCollator", "ensure_chat_template", "IGNORE_INDEX"]

IGNORE_INDEX = -100

# Used only when a tokenizer ships without a chat template (e.g. tiny test models).
FALLBACK_CHAT_TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|>\n{{ m['content'] }}<|end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>\n{% endif %}"
)


def load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            msgs = row.get("messages")
            if not msgs or not any(m.get("role") == "assistant" for m in msgs):
                raise ValueError(f"{path}:{i}: each row needs a 'messages' list with at least one assistant turn")
            rows.append(row)
    return rows


def ensure_chat_template(tokenizer) -> None:
    if not getattr(tokenizer, "chat_template", None):
        tokenizer.chat_template = FALLBACK_CHAT_TEMPLATE
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token


def _assistant_char_spans(tokenizer, messages: list[dict]) -> tuple[str, list[tuple[int, int]]]:
    """Render the whole conversation and find the character span of each assistant reply.

    For assistant turn i, the rendered text of messages[:i] + generation prompt is a prefix
    of the full text, so the reply starts where that prefix ends and ends where the
    rendering of messages[:i+1] ends.
    """
    full = tokenizer.apply_chat_template(messages, tokenize=False)
    spans = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        before = tokenizer.apply_chat_template(messages[:i], tokenize=False, add_generation_prompt=True)
        through = tokenizer.apply_chat_template(messages[: i + 1], tokenize=False)
        if not full.startswith(before) or not full.startswith(through):
            raise ValueError("Chat template is not prefix-consistent; can't locate assistant turns")
        spans.append((len(before), len(through)))
    return full, spans


def build_example(tokenizer, messages: list[dict], max_length: int = 1024) -> dict[str, list[int]]:
    """Tokenize one conversation and mask everything except assistant replies.

    The span for a reply includes the template's end-of-turn token(s), so the model
    also learns when to stop.
    """
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required (offset mapping is used for masking)")
    text, spans = _assistant_char_spans(tokenizer, messages)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                    truncation=True, max_length=max_length)
    labels = []
    for tok_id, (start, end) in zip(enc["input_ids"], enc["offset_mapping"]):
        inside = end > start and any(s <= start < e for s, e in spans)
        labels.append(tok_id if inside else IGNORE_INDEX)
    return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": labels}


class SFTDataset(torch.utils.data.Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_length: int = 1024) -> None:
        ensure_chat_template(tokenizer)
        self.examples = []
        dropped = 0
        for row in rows:
            ex = build_example(tokenizer, row["messages"], max_length=max_length)
            if all(lbl == IGNORE_INDEX for lbl in ex["labels"]):
                dropped += 1  # assistant reply was truncated away entirely
                continue
            self.examples.append(ex)
        self.dropped = dropped

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, i: int) -> dict[str, list[int]]:
        return self.examples[i]


@dataclass
class DataCollator:
    """Right-pads a batch; padded positions are ignored by the loss."""

    pad_token_id: int

    def __call__(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        n = max(len(b["input_ids"]) for b in batch)

        def pad(key: str, value: int) -> torch.Tensor:
            return torch.tensor([b[key] + [value] * (n - len(b[key])) for b in batch], dtype=torch.long)

        return {
            "input_ids": pad("input_ids", self.pad_token_id),
            "attention_mask": pad("attention_mask", 0),
            "labels": pad("labels", IGNORE_INDEX),
        }
