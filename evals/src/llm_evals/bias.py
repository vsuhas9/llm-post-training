"""Cheap checks for the best-known LLM-judge biases.

- **Position bias:** in pairwise judging, does the verdict change when A and B are swapped?
  ``PairwiseJudge`` already runs both orders; this summarises how often they disagreed.
- **Verbosity bias:** do longer answers get higher scores regardless of quality? We report the
  Spearman correlation between response length and judge score, both overall and *within each
  human label*. A strong positive correlation inside "correct" answers is a red flag.
- **Self-preference:** do judges favour outputs from their own model family? Compare the judge's
  pass rate against the human (or execution) pass rate per source model; the gap per model is the
  number to look at.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Sequence

__all__ = ["position_consistency", "spearman", "verbosity_bias", "self_preference"]


def position_consistency(results: Sequence) -> dict:
    """Share of pairwise comparisons whose verdict survived swapping the order."""
    n = len(results)
    consistent = sum(1 for r in results if (r["position_consistent"] if isinstance(r, dict) else r.position_consistent))
    first_a = sum(1 for r in results if ((r["first"] if isinstance(r, dict) else r.first).get("winner") == "A"))
    return {"n": n, "consistent_rate": consistent / n if n else float("nan"),
            "first_pass_picks_A_rate": first_a / n if n else float("nan")}


def _ranks(xs: Sequence[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1  # average rank for ties
        i = j + 1
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) != len(y) or len(x) < 3:
        return float("nan")
    rx, ry = _ranks(x), _ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx) ** 0.5
    vy = sum((b - my) ** 2 for b in ry) ** 0.5
    return cov / (vx * vy) if vx and vy else float("nan")


def verbosity_bias(lengths: Sequence[int], scores: Sequence[float], human_labels: Sequence | None = None) -> dict:
    out = {"overall": spearman(lengths, scores)}
    if human_labels is not None:
        groups = defaultdict(lambda: ([], []))
        for ln, s, h in zip(lengths, scores, human_labels):
            groups[h][0].append(ln)
            groups[h][1].append(s)
        out["within_label"] = {str(h): spearman(ls, ss) for h, (ls, ss) in groups.items()}
    return out


def self_preference(sources: Sequence[str], judge_pass: Sequence[bool], reference_pass: Sequence[bool]) -> dict:
    """Per source model: judge pass rate minus reference (human/execution) pass rate."""
    stats = defaultdict(lambda: [0, 0, 0])
    for s, j, r in zip(sources, judge_pass, reference_pass):
        stats[s][0] += 1
        stats[s][1] += int(bool(j))
        stats[s][2] += int(bool(r))
    return {s: {"n": n, "judge_rate": jp / n, "reference_rate": rp / n, "gap": (jp - rp) / n}
            for s, (n, jp, rp) in stats.items()}
