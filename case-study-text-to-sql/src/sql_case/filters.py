"""Filters for sequence-level distillation: keep a teacher answer only if it's actually right.

``kd-generate --filter sql_case.filters:keep_if_correct`` calls ``keep(record, completion)`` for
every teacher output. ``record`` is the prompt line from ``prompts_train.jsonl``, which carries
``db_id`` and ``gold_sql``. We execute the teacher's SQL and keep it only if its result matches
the gold query's result.

This is the main reason sequence-level KD can beat plain SFT on gold labels. The student learns
from the teacher's phrasing of correct SQL, which is often more regular than the human-written
gold, and wrong teacher outputs never reach the training set.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from llm_evals.sql.execution import score_prediction
from llm_evals.sql.normalize import extract_sql
from llm_evals.sql.spider import db_path, download_spider


@lru_cache(maxsize=1)
def _spider_root() -> Path:
    return download_spider(os.environ.get("SPIDER_DIR") or None)


def keep_if_correct(record: dict, completion: str) -> bool:
    sql = extract_sql(completion)
    if not sql:
        return False
    return score_prediction(db_path(record["db_id"], _spider_root()), sql, record["gold_sql"], timeout_s=5).correct


def keep_if_valid(record: dict, completion: str) -> bool:
    """Looser filter for ablations: keep any teacher SQL that executes, right or wrong."""
    sql = extract_sql(completion)
    if not sql:
        return False
    return score_prediction(db_path(record["db_id"], _spider_root()), sql, record["gold_sql"], timeout_s=5).pred_ok
