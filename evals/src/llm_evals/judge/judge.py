"""LLM-as-a-judge: pointwise rubric scoring and pairwise comparison.

A judge is a prompt + a parser. The two things that make judges trustworthy, and which this
module supports directly, are:

1. **Structured verdicts.** The judge must answer in JSON with a fixed set of fields, so we can
   parse it reliably and count unparseable answers instead of silently guessing.
2. **Bias controls.** Pairwise judges are run twice with the answers swapped. If the verdict
   flips with the order, the judge is reacting to position, not quality. We record that as
   ``position_consistent=False`` and treat the comparison as a tie.

Agreement with humans (Cohen's kappa) lives in ``llm_evals.agreement``. Always check that
before trusting a judge's numbers.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Sequence

from .backends import Backend
from .rubrics import Rubric

__all__ = ["JudgeResult", "PairwiseResult", "PointwiseJudge", "PairwiseJudge", "parse_json_verdict"]

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def parse_json_verdict(text: str) -> dict | None:
    """Find and parse the last JSON object in a response. Tolerates ```json fences and chatter."""
    text = re.sub(r"```(?:json)?", "", text)
    candidates = [m.group(0) for m in re.finditer(r"\{[^{}]*\}", text, re.DOTALL)]
    if not candidates and (m := _JSON_BLOCK.search(text)):
        candidates = [m.group(0)]
    for cand in reversed(candidates):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


@dataclass
class JudgeResult:
    score: float | None          # None when the judge's answer couldn't be parsed
    label: str | None
    reasoning: str = ""
    raw: str = ""
    parsed: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PairwiseResult:
    winner: str                   # "A", "B" or "tie"
    position_consistent: bool
    first: dict = field(default_factory=dict)    # verdict with original order
    second: dict = field(default_factory=dict)   # verdict with A/B swapped (mapped back)

    def to_dict(self) -> dict:
        return asdict(self)


class PointwiseJudge:
    """Score one response against a rubric."""

    def __init__(self, backend: Backend, rubric: Rubric, temperature: float = 0.0, max_tokens: int = 400):
        self.backend, self.rubric = backend, rubric
        self.temperature, self.max_tokens = temperature, max_tokens

    def judge(self, **fields: str) -> JudgeResult:
        messages = self.rubric.render(**fields)
        raw = self.backend.complete(messages, temperature=self.temperature, max_tokens=self.max_tokens)
        verdict = parse_json_verdict(raw)
        if verdict is None:
            return JudgeResult(score=None, label=None, raw=raw, parsed=False)
        score, label = self.rubric.interpret(verdict)
        return JudgeResult(score=score, label=label, reasoning=str(verdict.get("reasoning", "")),
                           raw=raw, parsed=score is not None)

    def judge_many(self, items: Sequence[dict]) -> list[JudgeResult]:
        return [self.judge(**{k: str(v) for k, v in it.items() if k in self.rubric.fields}) for it in items]


class PairwiseJudge:
    """Which of two responses is better? Asked twice, with the order swapped the second time."""

    def __init__(self, backend: Backend, rubric: Rubric, temperature: float = 0.0, max_tokens: int = 400,
                 swap: bool = True):
        if "response_a" not in rubric.fields or "response_b" not in rubric.fields:
            raise ValueError("a pairwise rubric needs {response_a} and {response_b} fields")
        self.backend, self.rubric, self.swap = backend, rubric, swap
        self.temperature, self.max_tokens = temperature, max_tokens

    def _ask(self, **fields: str) -> str | None:
        raw = self.backend.complete(self.rubric.render(**fields), temperature=self.temperature,
                                    max_tokens=self.max_tokens)
        verdict = parse_json_verdict(raw) or {}
        w = str(verdict.get("winner", "")).strip().upper()
        return w if w in {"A", "B", "TIE"} else None

    def compare(self, response_a: str, response_b: str, **context: str) -> PairwiseResult:
        first = self._ask(response_a=response_a, response_b=response_b, **context)
        if not self.swap:
            return PairwiseResult(winner=(first or "TIE").replace("TIE", "tie"), position_consistent=True,
                                  first={"winner": first})
        second_raw = self._ask(response_a=response_b, response_b=response_a, **context)
        second = {"A": "B", "B": "A"}.get(second_raw or "", second_raw)   # map back to original labels
        consistent = first is not None and first == second
        winner = first if consistent else "TIE"
        return PairwiseResult(winner=winner.replace("TIE", "tie"), position_consistent=consistent,
                              first={"winner": first}, second={"winner": second})
