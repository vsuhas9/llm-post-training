"""Chat-format data helpers shared by the scripts.

Every file in this folder uses the same JSONL record shape as the fine-tuning
folder:

    {"messages": [{"role": "system", "content": "..."},
                  {"role": "user", "content": "..."},
                  {"role": "assistant", "content": "..."}],
     ...any extra keys (e.g. "meta") are carried through untouched...}

Prompts for generation are the same, minus the final assistant turn.

Tokenization is done in exactly one place (``build_example``) so that the
logit cache and the training loop see byte-identical token sequences. The
training loop checks this against the ids stored in the cache.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import torch


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def iter_jsonl(path: str | Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: str | Path, records) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def split_prompt_and_answer(messages: list[dict]) -> tuple[list[dict], str]:
    """Return (messages before the final assistant turn, assistant text)."""
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("expected the last message to be the assistant turn")
    return messages[:-1], messages[-1]["content"]


def prompt_text(tokenizer, prompt_messages: list[dict]) -> str:
    """Render prompt messages with the model's chat template, ready for generation."""
    return tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)


@dataclass
class TokenizedExample:
    input_ids: list[int]  # prompt + completion (+ eos), possibly truncated
    prompt_len: int  # number of prompt tokens at the start of input_ids

    @property
    def num_completion_tokens(self) -> int:
        return len(self.input_ids) - self.prompt_len


def build_example(tokenizer, messages: list[dict], max_length: int) -> TokenizedExample:
    """Tokenize one chat example as prompt + completion.

    The prompt is rendered with ``add_generation_prompt=True`` and the
    completion is the assistant text followed by EOS, so the model learns to
    stop. Over-long examples are truncated from the end of the completion. The
    prompt is kept whole, and an example whose prompt alone exceeds
    ``max_length`` is rejected.
    """
    prompt_messages, answer = split_prompt_and_answer(messages)
    p_ids = tokenizer(prompt_text(tokenizer, prompt_messages), add_special_tokens=False)["input_ids"]
    a_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    if tokenizer.eos_token_id is not None:
        a_ids = a_ids + [tokenizer.eos_token_id]
    if len(p_ids) >= max_length:
        raise ValueError(f"prompt is {len(p_ids)} tokens, longer than max_length={max_length}")
    ids = (p_ids + a_ids)[:max_length]
    return TokenizedExample(input_ids=ids, prompt_len=len(p_ids))


def collate(examples: list[TokenizedExample], pad_id: int) -> dict[str, torch.Tensor]:
    """Right-pad a batch.

    Returns:
        input_ids       (B, L)
        attention_mask  (B, L)
        target_mask     (B, L-1)  True where position t predicts a completion
                                  token (that is, input_ids[:, t+1] is completion).
                                  It lines up with logits[:, :-1].
    """
    L = max(len(e.input_ids) for e in examples)
    B = len(examples)
    input_ids = torch.full((B, L), pad_id, dtype=torch.long)
    attention = torch.zeros((B, L), dtype=torch.long)
    target = torch.zeros((B, L - 1), dtype=torch.bool)
    for i, e in enumerate(examples):
        n = len(e.input_ids)
        input_ids[i, :n] = torch.tensor(e.input_ids)
        attention[i, :n] = 1
        # token j is a completion token for j in [prompt_len, n); it's predicted at position j-1
        target[i, e.prompt_len - 1 : n - 1] = True
    return {"input_ids": input_ids, "attention_mask": attention, "target_mask": target}


def pad_token_id(tokenizer) -> int:
    if tokenizer.pad_token_id is not None:
        return tokenizer.pad_token_id
    if tokenizer.eos_token_id is not None:
        return tokenizer.eos_token_id
    return 0
