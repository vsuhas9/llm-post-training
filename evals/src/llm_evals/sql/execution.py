"""Execution-based evaluation for text-to-SQL.

Two queries count as equivalent if they return the same result on the database.
Comparing strings is far too strict (``SELECT name FROM t`` vs ``SELECT t.name FROM t``),
so execution accuracy is the metric that matters. The rules here follow the usual
Spider convention:

- results are compared as multisets of rows (duplicates count)
- row order only matters when the gold query has an ORDER BY
- the predicted columns may come back in a different order (we try column permutations
  for up to ``max_permute_cols`` columns)
- floats are rounded before comparing so 0.30000000000000004 == 0.3

It's still an approximation: two different queries can return the same rows by luck on a
given database. The official "test-suite" evaluation addresses that by running against
several database variants. That's out of scope here, so treat this as an upper bound.
"""
from __future__ import annotations

import itertools
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

__all__ = ["ExecResult", "execute_sql", "results_match", "ExecutionScore", "score_prediction"]


@dataclass
class ExecResult:
    ok: bool
    rows: list[tuple] = field(default_factory=list)
    error: str | None = None
    seconds: float = 0.0


def _normalise_value(v: Any, float_digits: int) -> Any:
    if isinstance(v, float):
        return round(v, float_digits)
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    return v


def execute_sql(db_path: str | Path, sql: str, timeout_s: float = 10.0,
                max_rows: int = 100_000, float_digits: int = 6) -> ExecResult:
    """Run ``sql`` read-only against a SQLite file and return its rows (or the error).

    The database is opened in read-only mode, so a predicted ``DROP TABLE`` can't damage it,
    and a progress handler aborts queries that run longer than ``timeout_s``.
    """
    db_path = Path(db_path)
    if not db_path.exists():
        return ExecResult(ok=False, error=f"database not found: {db_path}")
    start = time.monotonic()
    deadline = start + timeout_s
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=timeout_s)
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        cur = conn.execute(sql)
        rows = cur.fetchmany(max_rows + 1)
        if len(rows) > max_rows:
            return ExecResult(ok=False, error=f"more than {max_rows} rows", seconds=time.monotonic() - start)
        rows = [tuple(_normalise_value(v, float_digits) for v in r) for r in rows]
        return ExecResult(ok=True, rows=rows, seconds=time.monotonic() - start)
    except sqlite3.OperationalError as e:
        msg = "timeout" if "interrupted" in str(e).lower() else str(e)
        return ExecResult(ok=False, error=msg, seconds=time.monotonic() - start)
    except (sqlite3.Error, ValueError) as e:  # ValueError: e.g. multiple statements
        return ExecResult(ok=False, error=str(e), seconds=time.monotonic() - start)
    finally:
        conn.close()


_ORDER_BY = re.compile(r"\border\s+by\b", re.IGNORECASE)


def results_match(pred: Sequence[tuple], gold: Sequence[tuple], order_matters: bool,
                  max_permute_cols: int = 6) -> bool:
    """True if ``pred`` and ``gold`` contain the same rows (see module docstring for the rules)."""
    if len(pred) != len(gold):
        return False
    if not gold:
        return True
    ncols = len(gold[0])
    if any(len(r) != ncols for r in pred):
        return False

    def same(p: Sequence[tuple]) -> bool:
        if order_matters:
            return list(p) == list(gold)
        return Counter(p) == Counter(gold)

    if same(pred):
        return True
    if ncols > max_permute_cols:
        return False
    # Column order differs? Try every permutation of the predicted columns.
    def col_signature(rows: Sequence[tuple], i: int) -> str:
        return repr(sorted(Counter(r[i] for r in rows).items(), key=repr))

    gold_cols = sorted(col_signature(gold, i) for i in range(ncols))
    pred_cols = sorted(col_signature(pred, i) for i in range(ncols))
    if gold_cols != pred_cols:  # cheap check: each column's values must match some gold column
        return False
    for perm in itertools.permutations(range(ncols)):
        if perm == tuple(range(ncols)):
            continue
        if same([tuple(r[i] for i in perm) for r in pred]):
            return True
    return False


@dataclass
class ExecutionScore:
    correct: bool
    pred_ok: bool
    gold_ok: bool
    error: str | None = None
    pred_rows: int = 0
    gold_rows: int = 0
    pred_seconds: float = 0.0


def score_prediction(db_path: str | Path, pred_sql: str, gold_sql: str, timeout_s: float = 10.0) -> ExecutionScore:
    """Execute both queries and compare results. A gold query that fails is reported, not scored as correct."""
    gold = execute_sql(db_path, gold_sql, timeout_s=timeout_s)
    pred = execute_sql(db_path, pred_sql, timeout_s=timeout_s)
    if not gold.ok:
        return ExecutionScore(False, pred.ok, False, error=f"gold failed: {gold.error}")
    if not pred.ok:
        return ExecutionScore(False, False, True, error=pred.error, gold_rows=len(gold.rows),
                              pred_seconds=pred.seconds)
    correct = results_match(pred.rows, gold.rows, order_matters=bool(_ORDER_BY.search(gold_sql)))
    return ExecutionScore(correct, True, True, pred_rows=len(pred.rows), gold_rows=len(gold.rows),
                          pred_seconds=pred.seconds)


def iter_scores(items: Iterable[dict], db_path_for: Any, timeout_s: float = 10.0):
    """Yield (item, ExecutionScore) for dicts with ``db_id``, ``pred_sql`` and ``gold_sql`` keys."""
    for item in items:
        yield item, score_prediction(db_path_for(item["db_id"]), item.get("pred_sql") or "", item["gold_sql"], timeout_s)
