"""Knowledge-distillation losses, written out by hand.

Notation used throughout:
    z_s, z_t   student / teacher logits for one token position, shape (V,)
    T          temperature
    p_s, p_t   softmax(z / T) of the student / teacher

Everything works on *flattened* token positions: tensors of shape (N, V) or
(N, k), where N is the number of completion tokens in the batch. Callers pick
out the positions they care about (completion tokens, no padding) before
calling these functions, or pass a boolean ``mask`` of shape (N,).

All losses return a scalar: the mean over the unmasked positions.
"""
from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F

Direction = Literal["forward", "reverse"]
SparseVariant = Literal["renorm", "rest"]


def _masked_mean(per_token: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return per_token.mean()
    mask = mask.to(per_token.dtype)
    return (per_token * mask).sum() / mask.sum().clamp_min(1.0)


# --------------------------------------------------------------------------
# Dense KL: both models' full logits are available (classic Hinton KD).
# --------------------------------------------------------------------------
def dense_kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 1.0,
    direction: Direction = "forward",
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """KL divergence between temperature-softened teacher and student.

    forward:  KL(p_t || p_s) = sum_v p_t(v) * (log p_t(v) - log p_s(v))
              "mean-seeking": the student is pushed to cover every token the
              teacher gives mass to. This is what Hinton et al. (2015) use.
    reverse:  KL(p_s || p_t) = sum_v p_s(v) * (log p_s(v) - log p_t(v))
              "mode-seeking": the student is penalised for putting mass where
              the teacher doesn't, so it concentrates on the teacher's main
              modes. MiniLLM (Gu et al., 2023) argues this suits generative
              LLMs, where a small student can't cover everything.

    Why multiply by T^2: the gradient of the softened KL w.r.t. the logits is
    (p_s - p_t) / T, and for large T, p_s - p_t is itself roughly
    (z_s - z_t) / (V * T). So the gradient shrinks like 1/T^2. Scaling the loss
    by T^2 keeps its gradient magnitude roughly independent of T, so changing
    the temperature doesn't silently change the effective learning rate or the
    CE/KD balance.

    The teacher is always detached: gradients only flow into the student.
    """
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"student {tuple(student_logits.shape)} and teacher {tuple(teacher_logits.shape)} logits differ; "
            "truncate both to the real tokenizer size first (see kd_lab.vocab.align_vocab)"
        )
    t = temperature
    log_p_s = F.log_softmax(student_logits.float() / t, dim=-1)
    log_p_t = F.log_softmax(teacher_logits.detach().float() / t, dim=-1)
    if direction == "forward":
        per_token = (log_p_t.exp() * (log_p_t - log_p_s)).sum(-1)
    elif direction == "reverse":
        per_token = (log_p_s.exp() * (log_p_s - log_p_t)).sum(-1)
    else:
        raise ValueError(f"unknown direction {direction!r}")
    return _masked_mean(per_token, mask) * (t * t)


# --------------------------------------------------------------------------
# Sparse top-k KL: we only kept the teacher's k most likely tokens per position.
# --------------------------------------------------------------------------
def sparse_topk_kd_loss(
    student_logits: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    teacher_topk_logprobs: torch.Tensor,
    temperature: float = 1.0,
    direction: Direction = "forward",
    variant: SparseVariant = "renorm",
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """KD against a cached teacher that only stored its top-k tokens.

    Args:
        student_logits:        (N, V) full student logits (already truncated to
                               the real vocab).
        teacher_topk_ids:      (N, k) token ids of the teacher's top-k.
        teacher_topk_logprobs: (N, k) the teacher's log-probabilities for those
                               ids, computed at temperature 1 over the full
                               (real) vocabulary.

    Two ways to turn k numbers into a distribution:

    variant="renorm" (default)
        Renormalise the teacher over its top-k:  q_i = softmax(logprob_i / T).
        Because log p_t(i) = z_t(i) - logsumexp(z_t), dividing by T and
        renormalising over the top-k gives exactly softmax(z_t / T) restricted
        to the top-k. So temperature works correctly even though we only
        cached temperature-1 log-probs. The tail is assumed to be zero.

        forward:  sum_i q_i (log q_i - log p_s(i)), with p_s the student's
                  *full-vocab* softmax at T. This is still >= 0. It's 0 only when
                  the student matches q on the top-k, which means the student is
                  also pushed to put ~no mass outside the teacher's top-k.
        reverse:  the student is renormalised over the same k ids, and we take
                  KL(student_k || q). Reverse KL needs the student's mass on the
                  support it's compared over, so we use the k-sparse support.

    variant="rest"
        Keep the teacher's leftover mass as an extra "everything else" bucket:
        k + 1 outcomes, teacher rest = 1 - sum_i p_t(i), and the student's rest
        is its mass on all other tokens. This is the *exact* KL between the two
        distributions coarsened to (top-k, rest), so it doesn't pretend the tail
        is zero. The catch: the tail's shape under a different temperature
        isn't known, so this variant only supports T = 1.

    Why renorm is the default: with k=20 the teacher's top-k usually holds the
    vast majority of its mass on code/SQL tokens, it supports temperature, and
    it's what most open-source top-k distillation does. "rest" is there for
    comparison and is more faithful when the teacher is uncertain (a flat tail).

    With k = V both variants reduce exactly to the dense KL.
    """
    if teacher_topk_ids.shape != teacher_topk_logprobs.shape:
        raise ValueError("teacher_topk_ids and teacher_topk_logprobs must have the same shape")
    vocab = student_logits.shape[-1]
    if int(teacher_topk_ids.max()) >= vocab:
        raise ValueError(
            f"teacher token id {int(teacher_topk_ids.max())} >= student vocab {vocab}; "
            "the cache and the student disagree on vocabulary size"
        )
    t = temperature
    ids = teacher_topk_ids.long()
    t_lp = teacher_topk_logprobs.detach().float()

    if variant == "renorm":
        log_q = F.log_softmax(t_lp / t, dim=-1)  # (N, k), teacher renormalised over top-k
        log_p_s_full = F.log_softmax(student_logits.float() / t, dim=-1)
        log_p_s = log_p_s_full.gather(-1, ids)  # (N, k), student full-vocab log-probs at those ids
        if direction == "forward":
            per_token = (log_q.exp() * (log_q - log_p_s)).sum(-1)
        elif direction == "reverse":
            log_s_k = log_p_s - torch.logsumexp(log_p_s, dim=-1, keepdim=True)  # renormalise over k
            per_token = (log_s_k.exp() * (log_s_k - log_q)).sum(-1)
        else:
            raise ValueError(f"unknown direction {direction!r}")
        return _masked_mean(per_token, mask) * (t * t)

    if variant == "rest":
        if t != 1.0:
            raise ValueError("variant='rest' is exact only at temperature 1; use variant='renorm' for T != 1")
        eps = 1e-8  # only used for the "rest" bucket, which can be ~0
        t_rest = (1.0 - t_lp.exp().sum(-1, keepdim=True)).clamp_min(0.0)
        log_teacher = torch.cat([t_lp, torch.log(t_rest + eps)], dim=-1)  # (N, k+1)

        log_p_s_full = F.log_softmax(student_logits.float(), dim=-1)
        log_s_k = log_p_s_full.gather(-1, ids)
        s_rest = (1.0 - log_s_k.exp().sum(-1, keepdim=True)).clamp_min(0.0)
        log_student = torch.cat([log_s_k, torch.log(s_rest + eps)], dim=-1)
        if direction == "forward":
            per_token = (log_teacher.exp() * (log_teacher - log_student)).sum(-1)
        elif direction == "reverse":
            per_token = (log_student.exp() * (log_student - log_teacher)).sum(-1)
        else:
            raise ValueError(f"unknown direction {direction!r}")
        return _masked_mean(per_token.clamp_min(0.0), mask)

    raise ValueError(f"unknown variant {variant!r}")


# --------------------------------------------------------------------------
# Combined objective
# --------------------------------------------------------------------------
def combined_loss(
    ce: torch.Tensor,
    kd: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """alpha * CE(ground truth) + (1 - alpha) * KD(teacher).

    alpha = 1 is plain supervised fine-tuning; alpha = 0 is pure distillation.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    return alpha * ce + (1.0 - alpha) * kd


def token_cross_entropy(
    student_logits: torch.Tensor, target_ids: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Standard next-token cross-entropy on flattened (N, V) logits."""
    per_token = F.cross_entropy(student_logits.float(), target_ids.long(), reduction="none")
    return _masked_mean(per_token, mask)
