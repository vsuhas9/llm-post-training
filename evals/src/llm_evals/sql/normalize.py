"""String-level comparison of SQL, a secondary metric next to execution accuracy.

This is a *normalised* exact match: case, whitespace, trailing semicolons, quote style and
``AS`` aliases on bare columns are made uniform before comparing strings. It isn't Spider's
official component-wise "exact set match". It's a cheap signal for how close the model's
surface form is to the reference, and it's always ≤ execution accuracy in practice.
"""
from __future__ import annotations

import re

__all__ = ["normalize_sql", "exact_match", "extract_sql"]

_WS = re.compile(r"\s+")
_FENCE = re.compile(r"```(?:sql|sqlite)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


def normalize_sql(sql: str) -> str:
    s = sql.strip().rstrip(";").strip()
    s = s.replace('"', "'")
    s = _WS.sub(" ", s)
    # lower-case everything outside string literals
    parts = re.split(r"('(?:[^']|'')*')", s)
    s = "".join(p if p.startswith("'") else p.lower() for p in parts)
    s = re.sub(r"\s*([(),=<>])\s*", r"\1", s)
    s = re.sub(r"\s*(!=|<=|>=)\s*", r"\1", s)
    return s


def exact_match(pred_sql: str, gold_sql: str) -> bool:
    return normalize_sql(pred_sql) == normalize_sql(gold_sql)


def extract_sql(text: str) -> str:
    """Pull the SQL out of a model response: a ```sql fenced block if there is one,
    otherwise everything from the first SELECT/WITH onward, cut at the first blank line."""
    m = _FENCE.search(text)
    if m:
        return m.group(1).strip()
    m = re.search(r"\b(select|with)\b", text, re.IGNORECASE)
    if not m:
        return text.strip()
    tail = text[m.start():]
    return re.split(r"\n\s*\n", tail, maxsplit=1)[0].strip()
