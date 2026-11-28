import json

from llm_evals.cli import main
from llm_evals.runner import read_jsonl, write_jsonl


def test_sql_and_compare_commands(spider_dir, tmp_path, capsys):
    base = [
        {"id": "1", "db_id": "concert", "gold_sql": "SELECT count(*) FROM singer", "pred_sql": "SELECT count(*) FROM singer"},
        {"id": "2", "db_id": "concert", "gold_sql": "SELECT name FROM singer WHERE age > 25", "response": "```sql\nSELECT name FROM singer\n```"},
        {"id": "3", "db_id": "concert", "gold_sql": "SELECT venue FROM concert", "pred_sql": "SELECT venu FROM concert"},
    ]
    better = [dict(base[0]), {**base[1], "response": "SELECT name FROM singer WHERE age > 25"}, dict(base[2])]
    write_jsonl(tmp_path / "base.jsonl", base)
    write_jsonl(tmp_path / "better.jsonl", better)

    main(["sql", str(tmp_path / "base.jsonl"), "--out", str(tmp_path / "runs/base"), "--spider-dir", str(spider_dir)])
    main(["sql", str(tmp_path / "better.jsonl"), "--out", str(tmp_path / "runs/better"), "--spider-dir", str(spider_dir)])
    out = capsys.readouterr().out
    assert "33.3%" in out and "66.7%" in out and "unknown_column=1" in out

    summary = json.loads((tmp_path / "runs/base/summary.json").read_text())
    assert summary["execution_accuracy"] == 1 / 3 and summary["errors"] == {"wrong_result": 1, "unknown_column": 1}
    results = read_jsonl(tmp_path / "runs/base/results.jsonl")
    assert results[1]["pred_sql"] == "SELECT name FROM singer"  # extracted from the fenced response

    main(["compare", str(tmp_path / "runs/base/results.jsonl"), str(tmp_path / "runs/better/results.jsonl")])
    assert "1 improved, 0 regressed" in capsys.readouterr().out


def test_agreement_command(tmp_path, capsys):
    write_jsonl(tmp_path / "human.jsonl", [{"id": str(i), "label": lab} for i, lab in enumerate(["equivalent", "not_equivalent"] * 5)])
    write_jsonl(tmp_path / "judged.jsonl", [{"id": str(i), "label": lab} for i, lab in enumerate(["equivalent", "not_equivalent"] * 5)])
    main(["agreement", str(tmp_path / "human.jsonl"), str(tmp_path / "judged.jsonl")])
    assert "kappa=1.000" in capsys.readouterr().out
