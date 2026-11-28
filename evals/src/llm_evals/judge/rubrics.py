"""Judge rubrics: a prompt template plus how to read the verdict.

Write rubrics the way you'd brief a careful human grader: define each score level, ask for the
reasoning *before* the verdict, and keep the output format tiny. The built-in ones below are the
ones the text-to-SQL case study uses. Copy one as a starting point for your own tasks.
"""
from __future__ import annotations

import string
from dataclasses import dataclass, field
from typing import Callable

__all__ = ["Rubric", "SQL_EQUIVALENCE", "SQL_EXPLANATION_QUALITY", "PAIRWISE_SQL", "BUILTIN_RUBRICS"]


@dataclass
class Rubric:
    name: str
    system: str
    user_template: str
    # verdict dict -> (numeric score or None, label or None)
    interpret: Callable[[dict], tuple[float | None, str | None]]
    fields: tuple[str, ...] = field(default=())

    def __post_init__(self):
        if not self.fields:
            self.fields = tuple(f for _, f, _, _ in string.Formatter().parse(self.user_template) if f)

    def render(self, **values: str) -> list[dict]:
        missing = [f for f in self.fields if f not in values]
        if missing:
            raise KeyError(f"rubric '{self.name}' is missing fields: {missing}")
        return [{"role": "system", "content": self.system},
                {"role": "user", "content": self.user_template.format(**{f: values[f] for f in self.fields})}]


def _binary(verdict: dict) -> tuple[float | None, str | None]:
    v = str(verdict.get("verdict", "")).strip().lower()
    if v in {"equivalent", "yes", "correct", "true", "1"}:
        return 1.0, "equivalent"
    if v in {"not_equivalent", "not equivalent", "no", "incorrect", "false", "0"}:
        return 0.0, "not_equivalent"
    return None, None


def _likert(lo: int, hi: int) -> Callable[[dict], tuple[float | None, str | None]]:
    def interpret(verdict: dict):
        try:
            s = int(round(float(verdict.get("score"))))
        except (TypeError, ValueError):
            return None, None
        return (float(s), str(s)) if lo <= s <= hi else (None, None)
    return interpret


SQL_EQUIVALENCE = Rubric(
    name="sql_equivalence",
    system=("You are a meticulous SQL reviewer. You decide whether a candidate SQL query answers the user's "
            "question correctly for the given SQLite schema, using the reference query as a guide. Different "
            "but equivalent formulations are fine. Judge the meaning, not the style."),
    user_template=(
        "Schema:\n{schema}\n\nQuestion: {question}\n\nReference SQL:\n{gold_sql}\n\nCandidate SQL:\n{pred_sql}\n\n"
        "Would the candidate return the same answer as the reference for every valid database with this schema? "
        "Consider joins, filters, grouping, aggregation, DISTINCT, ordering only if the question asks for it, "
        "and LIMIT.\n\n"
        'Think step by step, then answer with only this JSON on the last line:\n'
        '{{"reasoning": "<one or two sentences>", "verdict": "equivalent" | "not_equivalent"}}'),
    interpret=_binary,
)

SQL_EXPLANATION_QUALITY = Rubric(
    name="sql_explanation_quality",
    system="You grade explanations of SQL queries written for a data analyst who knows basic SQL.",
    user_template=(
        "Question: {question}\n\nSQL:\n{pred_sql}\n\nExplanation to grade:\n{explanation}\n\n"
        "Score from 1 to 5:\n"
        "5 = accurate, covers every clause that matters, concise\n"
        "4 = accurate with a minor omission\n"
        "3 = mostly accurate but misses or blurs an important clause\n"
        "2 = contains a factual error about what the query does\n"
        "1 = wrong or unrelated\n\n"
        'Answer with only this JSON on the last line:\n{{"reasoning": "<one sentence>", "score": <1-5>}}'),
    interpret=_likert(1, 5),
)

PAIRWISE_SQL = Rubric(
    name="pairwise_sql",
    system=("You compare two SQL answers to the same question. Prefer the one that is correct; if both are "
            "correct or both wrong, prefer the simpler, clearer one, or call it a tie. Ignore which one comes first."),
    user_template=(
        "Schema:\n{schema}\n\nQuestion: {question}\n\nAnswer A:\n{response_a}\n\nAnswer B:\n{response_b}\n\n"
        'Answer with only this JSON on the last line:\n{{"reasoning": "<one or two sentences>", "winner": "A" | "B" | "tie"}}'),
    interpret=lambda v: (None, str(v.get("winner"))),
)

BUILTIN_RUBRICS = {r.name: r for r in (SQL_EQUIVALENCE, SQL_EXPLANATION_QUALITY, PAIRWISE_SQL)}
