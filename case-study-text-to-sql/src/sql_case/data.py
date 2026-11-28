"""Build the JSONL files every stage reads.

All files share the chat format used by ``fine-tuning/`` and ``distillation/``:
``{"id", "db_id", "messages": [system, user, (assistant)]}``. Extra keys are ignored by the trainers.

- ``sft_gold.jsonl``: Spider train, with the human-written SQL as the answer (plain SFT baseline)
- ``prompts_train.jsonl``: the same questions without the answer (input to the teacher)
- ``eval_dev.jsonl``: Spider dev prompts plus gold SQL (input to inference + scoring)
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from llm_evals.runner import write_jsonl
from llm_evals.sql.spider import download_spider, load_split

from .prompts import build_messages


def build(out_dir: Path, spider_dir: Path | None = None, train_limit: int | None = None,
          dev_limit: int | None = None, seed: int = 0) -> dict[str, int]:
    root = Path(spider_dir) if spider_dir else download_spider()
    train = load_split("train", root)
    random.Random(seed).shuffle(train)
    if train_limit:
        train = train[:train_limit]
    dev = load_split("dev", root, limit=dev_limit)

    write_jsonl(out_dir / "sft_gold.jsonl", (
        {"id": e.id, "db_id": e.db_id, "gold_sql": e.gold_sql,
         "messages": build_messages(e.question, e.db_id, root, answer_sql=e.gold_sql)} for e in train))
    write_jsonl(out_dir / "prompts_train.jsonl", (
        {"id": e.id, "db_id": e.db_id, "gold_sql": e.gold_sql,
         "messages": build_messages(e.question, e.db_id, root)} for e in train))
    write_jsonl(out_dir / "eval_dev.jsonl", (
        {"id": e.id, "db_id": e.db_id, "question": e.question, "gold_sql": e.gold_sql,
         "messages": build_messages(e.question, e.db_id, root)} for e in dev))
    return {"train": len(train), "dev": len(dev)}


def main() -> None:
    p = argparse.ArgumentParser(description="Build Spider JSONL files for every stage")
    p.add_argument("--out", default="data")
    p.add_argument("--spider-dir", default=None)
    p.add_argument("--train-limit", type=int)
    p.add_argument("--dev-limit", type=int)
    a = p.parse_args()
    counts = build(Path(a.out), Path(a.spider_dir) if a.spider_dir else None, a.train_limit, a.dev_limit)
    print(f"wrote {counts['train']} train and {counts['dev']} dev examples to {a.out}/")


if __name__ == "__main__":
    main()
