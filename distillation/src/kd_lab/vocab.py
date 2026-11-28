"""Vocabulary alignment between teacher and student.

Models in the same family share a tokenizer but often pad their embedding /
LM-head matrices to different sizes for hardware efficiency. For the default
pair:

    tokenizer (real tokens)          151,665
    Qwen2.5-Coder-0.5B / 1.5B head   151,936
    Qwen2.5-Coder-7B head            152,064

The extra rows are never produced by the tokenizer and are untrained. If you
take a softmax over them you leak probability mass into fake tokens, and you
can't compare teacher and student logits element-wise because the shapes
differ. The fix is simple: slice every logit tensor to the real vocabulary
before softmax/top-k. Token ids are identical across the family, so after
slicing, column i means the same token in both models.
"""
from __future__ import annotations

import torch


def real_vocab_size(tokenizer) -> int:
    """Number of real tokens, including added special tokens (``len(tokenizer)``)."""
    return len(tokenizer)


def align_vocab(logits: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Drop padded logit columns so only real token ids remain.

    Raises if the model's head is *smaller* than the tokenizer, which means the
    teacher and student don't actually share a vocabulary.
    """
    if logits.shape[-1] < vocab_size:
        raise ValueError(
            f"logits have {logits.shape[-1]} columns but the tokenizer has {vocab_size} tokens; "
            "these models do not share a vocabulary"
        )
    return logits[..., :vocab_size]


def check_same_tokenizer(teacher_tok, student_tok) -> None:
    """Fail early if the teacher and student tokenizers differ."""
    if len(teacher_tok) != len(student_tok) or teacher_tok.get_vocab() != student_tok.get_vocab():
        raise ValueError(
            "teacher and student tokenizers differ; logit-level KD needs a shared vocabulary "
            "(use sequence-level KD instead, which only needs text)"
        )
