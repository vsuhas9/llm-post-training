"""Command-line entry point: ``llm-evals <command> ...``

    llm-evals spider-download                         # fetch + verify the Spider databases
    llm-evals sql preds.jsonl --out runs/base         # execution accuracy, exact match, error breakdown
    llm-evals judge items.jsonl --rubric sql_equivalence --model qwen2.5:7b --out judged.jsonl
    llm-evals agreement human.jsonl judged.jsonl      # Cohen's kappa of a judge vs your labels
    llm-evals compare runs/base/results.jsonl runs/sft/results.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import agreement, compare
from .judge import BUILTIN_RUBRICS, OpenAICompatibleBackend, PointwiseJudge
from .runner import evaluate_sql_predictions, read_jsonl, summarise, summary_markdown, write_jsonl
from .sql import spider


def _cmd_spider_download(a) -> None:
    root = spider.download_spider(a.dir)
    print(root)


def _cmd_sql(a) -> None:
    root = spider.download_spider(a.spider_dir) if a.spider_dir is None else Path(a.spider_dir)
    preds = read_jsonl(a.predictions)
    results = evaluate_sql_predictions(preds, lambda db: spider.db_path(db, root), timeout_s=a.timeout, workers=a.workers)
    s = summarise(results, name=a.name or Path(a.predictions).stem)
    out = Path(a.out)
    write_jsonl(out / "results.jsonl", results)
    (out / "summary.json").write_text(json.dumps(s, indent=2))
    print(summary_markdown([s]))
    if s["errors"]:
        print("\nerrors:", ", ".join(f"{k}={v}" for k, v in sorted(s["errors"].items(), key=lambda kv: -kv[1])))


def _cmd_judge(a) -> None:
    rubric = BUILTIN_RUBRICS[a.rubric]
    judge = PointwiseJudge(OpenAICompatibleBackend(a.model, base_url=a.base_url, api_key_env=a.api_key_env), rubric)
    items = read_jsonl(a.items)
    if a.limit:
        items = items[: a.limit]
    rows = []
    for i, it in enumerate(items, 1):
        r = judge.judge(**{k: str(it.get(k, "")) for k in rubric.fields})
        rows.append({"id": it["id"], "judge": judge.backend.name, "rubric": rubric.name, **r.to_dict()})
        print(f"\r{i}/{len(items)}", end="", file=sys.stderr)
    print(file=sys.stderr)
    write_jsonl(a.out, rows)
    parsed = [r for r in rows if r["parsed"]]
    print(f"{len(parsed)}/{len(rows)} verdicts parsed; mean score {sum(r['score'] for r in parsed) / max(len(parsed), 1):.3f}")


def _cmd_agreement(a) -> None:
    human = {r["id"]: r[a.human_field] for r in read_jsonl(a.human)}
    judged = {r["id"]: r[a.judge_field] for r in read_jsonl(a.judged) if r.get(a.judge_field) is not None}
    ids = sorted(set(human) & set(judged))
    rep = agreement.agreement_report([human[i] for i in ids], [judged[i] for i in ids], weights=a.weights)
    lo, hi = rep.kappa_ci
    print(f"n={rep.n}  agreement={rep.percent_agreement:.1%}  kappa={rep.kappa:.3f} "
          f"(95% CI {lo:.3f}–{hi:.3f}, {rep.interpretation})")
    print("confusion (human → judge):", json.dumps(rep.confusion))


def _cmd_compare(a) -> None:
    def load(p):
        return {r["id"]: bool(r[a.field]) for r in read_jsonl(p)}
    c = compare.compare_runs(load(a.run_a), load(a.run_b))
    print(c.summary())
    if a.show:
        print("\nregressions:", ", ".join(c.regressions[: a.show]) or "none")
        print("improvements:", ", ".join(c.improvements[: a.show]) or "none")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="llm-evals", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("spider-download", help="download and verify the Spider databases")
    d.add_argument("--dir", default=None, help="target folder (default: $SPIDER_DIR or ~/.cache/llm-post-training/spider)")
    d.set_defaults(fn=_cmd_spider_download)

    s = sub.add_parser("sql", help="score text-to-SQL predictions by execution")
    s.add_argument("predictions")
    s.add_argument("--out", required=True)
    s.add_argument("--name")
    s.add_argument("--spider-dir", default=None)
    s.add_argument("--timeout", type=float, default=10.0)
    s.add_argument("--workers", type=int, default=4)
    s.set_defaults(fn=_cmd_sql)

    j = sub.add_parser("judge", help="run an LLM judge over items (OpenAI-compatible endpoint)")
    j.add_argument("items")
    j.add_argument("--rubric", choices=sorted(BUILTIN_RUBRICS), required=True)
    j.add_argument("--model", required=True)
    j.add_argument("--base-url", default="http://localhost:11434/v1")
    j.add_argument("--api-key-env", default="OPENAI_API_KEY")
    j.add_argument("--limit", type=int)
    j.add_argument("--out", required=True)
    j.set_defaults(fn=_cmd_judge)

    g = sub.add_parser("agreement", help="judge vs human labels (Cohen's kappa)")
    g.add_argument("human")
    g.add_argument("judged")
    g.add_argument("--human-field", default="label")
    g.add_argument("--judge-field", default="label")
    g.add_argument("--weights", choices=["linear", "quadratic"], default=None)
    g.set_defaults(fn=_cmd_agreement)

    c = sub.add_parser("compare", help="paired comparison of two runs (McNemar)")
    c.add_argument("run_a")
    c.add_argument("run_b")
    c.add_argument("--field", default="exec_correct")
    c.add_argument("--show", type=int, default=10)
    c.set_defaults(fn=_cmd_compare)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
