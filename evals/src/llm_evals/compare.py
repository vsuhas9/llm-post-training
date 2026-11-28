"""Is model B actually better than model A on the same eval set?

Both runs score the *same* items, so the right test is a paired one. McNemar's test only looks
at items where the two runs disagree (A right / B wrong vs A wrong / B right). With small eval
sets a 2-point gain is often noise, and this tells you which. We also list the flipped items,
because reading the regressions is usually more useful than the p-value.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

__all__ = ["mcnemar_exact", "RunComparison", "compare_runs"]


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value. b = A right & B wrong, c = A wrong & B right."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


@dataclass
class RunComparison:
    n: int
    accuracy_a: float
    accuracy_b: float
    delta: float
    a_only: int                    # A correct, B wrong (regressions)
    b_only: int                    # B correct, A wrong (improvements)
    p_value: float
    regressions: list[str] = field(default_factory=list)
    improvements: list[str] = field(default_factory=list)

    def summary(self) -> str:
        sig = "significant" if self.p_value < 0.05 else "not significant"
        return (f"A {self.accuracy_a:.1%} → B {self.accuracy_b:.1%} ({self.delta:+.1%}) on {self.n} items; "
                f"{self.b_only} improved, {self.a_only} regressed; McNemar p={self.p_value:.3g} ({sig} at 0.05)")


def compare_runs(a: dict[str, bool], b: dict[str, bool]) -> RunComparison:
    """``a`` and ``b`` map item id -> correct. Only ids present in both runs are compared."""
    ids = sorted(set(a) & set(b))
    if not ids:
        raise ValueError("the two runs share no item ids")
    regress = [i for i in ids if a[i] and not b[i]]
    improve = [i for i in ids if b[i] and not a[i]]
    acc_a = sum(a[i] for i in ids) / len(ids)
    acc_b = sum(b[i] for i in ids) / len(ids)
    return RunComparison(n=len(ids), accuracy_a=acc_a, accuracy_b=acc_b, delta=acc_b - acc_a,
                         a_only=len(regress), b_only=len(improve), p_value=mcnemar_exact(len(regress), len(improve)),
                         regressions=regress, improvements=improve)
