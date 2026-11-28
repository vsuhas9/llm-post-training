"""One prompt format, used everywhere: baselines, training data, teacher generation, evaluation.

Keeping it identical across stages matters. If the student is trained on one prompt and
evaluated on another, you're measuring prompt sensitivity, not distillation.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from llm_evals.sql.spider import db_path, schema_ddl

SYSTEM = ("You are an expert SQLite developer. Given a database schema and a question, write one SQLite query "
          "that answers it. Return only the SQL in a ```sql code block.")

USER_TEMPLATE = "Database schema:\n{schema}\n\nQuestion: {question}"


@lru_cache(maxsize=512)
def schema_for(db_id: str, spider_dir: str, sample_rows: int = 3) -> str:
    return schema_ddl(db_path(db_id, Path(spider_dir)), sample_rows=sample_rows)


def build_messages(question: str, db_id: str, spider_dir: str | Path, sample_rows: int = 3,
                   answer_sql: str | None = None) -> list[dict]:
    """Chat messages for one example. Pass ``answer_sql`` to include the assistant turn (training data)."""
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER_TEMPLATE.format(schema=schema_for(db_id, str(spider_dir), sample_rows),
                                                             question=question.strip())}]
    if answer_sql is not None:
        msgs.append({"role": "assistant", "content": f"```sql\n{answer_sql.strip().rstrip(';')}\n```"})
    return msgs
