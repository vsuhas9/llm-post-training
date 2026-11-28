import json

from llm_evals.cli import main as evals_main
from llm_evals.runner import read_jsonl, write_jsonl

from sql_case.data import build
from sql_case.prompts import SYSTEM, build_messages
from sql_case.results import collect, to_markdown


def test_prompt_contains_schema_and_question(spider_dir):
    msgs = build_messages("How many singers?", "concert", spider_dir)
    assert msgs[0] == {"role": "system", "content": SYSTEM}
    assert "CREATE TABLE singer" in msgs[1]["content"] and "Question: How many singers?" in msgs[1]["content"]
    with_answer = build_messages("q", "concert", spider_dir, answer_sql="SELECT 1;")
    assert with_answer[-1] == {"role": "assistant", "content": "```sql\nSELECT 1\n```"}


def test_build_writes_all_files(spider_dir, tmp_path):
    counts = build(tmp_path, spider_dir)
    assert counts == {"train": 4, "dev": 2}
    sft = read_jsonl(tmp_path / "sft_gold.jsonl")
    prompts = read_jsonl(tmp_path / "prompts_train.jsonl")
    dev = read_jsonl(tmp_path / "eval_dev.jsonl")
    assert [m["role"] for m in sft[0]["messages"]] == ["system", "user", "assistant"]
    assert [m["role"] for m in prompts[0]["messages"]] == ["system", "user"]
    assert {r["id"] for r in sft} == {r["id"] for r in prompts}
    assert dev[0]["gold_sql"] == "SELECT count(*) FROM singer" and "question" in dev[0]


def test_results_table_end_to_end(spider_dir, tmp_path):
    build(tmp_path / "data", spider_dir)
    dev = read_jsonl(tmp_path / "data/eval_dev.jsonl")
    for name, sqls in {"base": ["SELECT count(*) FROM singer", "SELECT name FROM singer"],
                       "sft": ["SELECT count(*) FROM singer", "SELECT name FROM singer WHERE country='France'"]}.items():
        run = tmp_path / "runs" / name
        write_jsonl(run / "predictions.jsonl", [{**{k: r[k] for k in ("id", "db_id", "gold_sql")}, "pred_sql": s}
                                                for r, s in zip(dev, sqls)])
        (run / "generation.json").write_text(json.dumps({"model": "m", "adapter": "a" if name == "sft" else None,
                                                         "seconds_per_query": 0.05}))
        evals_main(["sql", str(run / "predictions.jsonl"), "--out", str(run), "--spider-dir", str(spider_dir)])
    rows = collect([tmp_path / "runs/base", tmp_path / "runs/sft"])
    assert [r["exec_acc"] for r in rows] == [0.5, 1.0]
    md = to_markdown(rows)
    assert "| sft | m + LoRA | 100.0% |" in md and "| 50 |" in md
