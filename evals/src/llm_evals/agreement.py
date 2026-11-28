"""How far can you trust a judge? Measure it against human labels.

Raw percent agreement is misleading when one label dominates: if 80% of answers are correct,
a judge that always says "correct" agrees 80% of the time while knowing nothing. Cohen's kappa
corrects for that by subtracting the agreement you'd expect by chance:

    kappa = (p_observed - p_chance) / (1 - p_chance)

Rough reading (Landis & Koch): < 0.2 slight, 0.2–0.4 fair, 0.4–0.6 moderate, 0.6–0.8 substantial,
> 0.8 almost perfect. For ordinal scores (1–5), use quadratic weighting so being off by one
counts less than being off by four.
"""
from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from typing import Hashable, Sequence

__all__ = ["cohen_kappa", "percent_agreement", "confusion_matrix", "bootstrap_ci", "AgreementReport",
           "agreement_report", "interpret_kappa"]


def percent_agreement(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    _check(a, b)
    return sum(x == y for x, y in zip(a, b)) / len(a)


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable], weights: str | None = None) -> float:
    """Cohen's kappa between two raters. ``weights`` = None, "linear" or "quadratic" (ordinal labels)."""
    _check(a, b)
    labels = sorted(set(a) | set(b), key=lambda v: (str(type(v)), v))
    k = len(labels)
    if k == 1:
        return 1.0  # both raters used one identical label everywhere
    idx = {lab: i for i, lab in enumerate(labels)}
    n = len(a)
    obs = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        obs[idx[x]][idx[y]] += 1 / n
    row = [sum(r) for r in obs]
    col = [sum(obs[i][j] for i in range(k)) for j in range(k)]

    if weights is None:
        w = [[0.0 if i == j else 1.0 for j in range(k)] for i in range(k)]
    else:
        positions = [float(lab) for lab in labels]  # ordinal labels must be numeric
        span = max(positions) - min(positions)
        p = 1 if weights == "linear" else 2
        w = [[(abs(positions[i] - positions[j]) / span) ** p for j in range(k)] for i in range(k)]
    observed_disagreement = sum(w[i][j] * obs[i][j] for i in range(k) for j in range(k))
    expected_disagreement = sum(w[i][j] * row[i] * col[j] for i in range(k) for j in range(k))
    if expected_disagreement == 0:
        return 1.0 if observed_disagreement == 0 else 0.0
    return 1 - observed_disagreement / expected_disagreement


def confusion_matrix(human: Sequence[Hashable], judge: Sequence[Hashable]) -> dict:
    """{human_label: {judge_label: count}}"""
    _check(human, judge)
    out: dict = {}
    for h, j in zip(human, judge):
        out.setdefault(h, Counter())[j] += 1
    return {h: dict(c) for h, c in out.items()}


def bootstrap_ci(a: Sequence, b: Sequence, stat=cohen_kappa, n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 0, **kwargs) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for a paired statistic (resampling items)."""
    _check(a, b)
    rng = random.Random(seed)
    n = len(a)
    vals = []
    for _ in range(n_boot):
        ids = [rng.randrange(n) for _ in range(n)]
        vals.append(stat([a[i] for i in ids], [b[i] for i in ids], **kwargs))
    vals.sort()
    return vals[int(alpha / 2 * n_boot)], vals[int((1 - alpha / 2) * n_boot) - 1]


def interpret_kappa(k: float) -> str:
    for bound, word in [(0.0, "worse than chance"), (0.2, "slight"), (0.4, "fair"), (0.6, "moderate"),
                        (0.8, "substantial")]:
        if k < bound:
            return word
    return "almost perfect"


@dataclass
class AgreementReport:
    n: int
    percent_agreement: float
    kappa: float
    kappa_ci: tuple[float, float]
    interpretation: str
    confusion: dict
    weights: str | None

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def agreement_report(human: Sequence, judge: Sequence, weights: str | None = None, n_boot: int = 2000) -> AgreementReport:
    k = cohen_kappa(human, judge, weights=weights)
    return AgreementReport(n=len(human), percent_agreement=percent_agreement(human, judge), kappa=k,
                           kappa_ci=bootstrap_ci(human, judge, n_boot=n_boot, weights=weights),
                           interpretation=interpret_kappa(k), confusion=confusion_matrix(human, judge),
                           weights=weights)


def _check(a: Sequence, b: Sequence) -> None:
    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} vs {len(b)}")
    if not a:
        raise ValueError("no items")
