"""Score a predictions file and write per-item results plus a summary.

Predictions are JSONL, one object per line:

    {"id": "dev-0", "db_id": "concert_singer", "question": "...", "gold_sql": "...",
     "pred_sql": "SELECT ..."}            # or "response": "<raw model output>"

If only ``response`` is given, the SQL is extracted from it (fenced block or first SELECT).
"""
from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterable

from .sql.execution import score_prediction
from .sql.normalize import exact_match, extract_sql

__all__ = ["read_jsonl", "write_jsonl", "evaluate_sql_predictions", "summarise", "summary_markdown"]


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _error_kind(err: str | None) -> str:
    if not err:
        return "wrong_result"
    e = err.lower()
    for key, kind in [("timeout", "timeout"), ("no such column", "unknown_column"), ("no such table", "unknown_table"),
                      ("syntax error", "syntax_error"), ("ambiguous", "ambiguous_column"), ("gold failed", "gold_failed")]:
        if key in e:
            return kind
    return "other_error"


def evaluate_sql_predictions(preds: list[dict], db_path_for: Callable[[str], Path], timeout_s: float = 10.0,
                             workers: int = 4) -> list[dict]:
    def one(p: dict) -> dict:
        pred_sql = p.get("pred_sql") or extract_sql(p.get("response", ""))
        s = score_prediction(db_path_for(p["db_id"]), pred_sql, p["gold_sql"], timeout_s=timeout_s)
        return {"id": p["id"], "db_id": p["db_id"], "question": p.get("question"), "gold_sql": p["gold_sql"],
                "pred_sql": pred_sql, "exec_correct": s.correct, "exact_match": exact_match(pred_sql, p["gold_sql"]),
                "pred_valid": s.pred_ok, "error": s.error,
                "error_kind": None if s.correct else _error_kind(s.error), "pred_seconds": round(s.pred_seconds, 4)}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, preds))


def summarise(results: list[dict], name: str = "run") -> dict:
    n = len(results)
    scored = [r for r in results if r["error_kind"] != "gold_failed"]
    m = len(scored) or 1
    return {
        "name": name, "n": n, "n_scored": len(scored),
        "execution_accuracy": sum(r["exec_correct"] for r in scored) / m,
        "exact_match": sum(r["exact_match"] for r in scored) / m,
        "valid_sql_rate": sum(r["pred_valid"] for r in scored) / m,
        "errors": dict(Counter(r["error_kind"] for r in scored if r["error_kind"])),
        "gold_failed": n - len(scored),
    }


def summary_markdown(summaries: list[dict]) -> str:
    lines = ["| Run | N | Execution acc. | Exact match | Valid SQL |", "|---|---|---|---|---|"]
    for s in summaries:
        lines.append(f"| {s['name']} | {s['n_scored']} | {s['execution_accuracy']:.1%} | {s['exact_match']:.1%} | "
                     f"{s['valid_sql_rate']:.1%} |")
    return "\n".join(lines)
