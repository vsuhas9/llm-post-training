"""Collect every scored run into the results table for the README.

Each run folder (``runs/<name>/``) has:
- ``summary.json``     from ``llm-evals sql`` (accuracy numbers)
- ``generation.json``  from ``sql_case.infer`` (model, timing)
- optionally ``train_summary.json`` copied from the trainer (trainable params, train time)

Latency is reported as **GPU-seconds per 1,000 queries** measured on your hardware, rather than a dollar
cost, because GPU prices vary. Multiply by your $/GPU-second to get a cost.

    python -m sql_case.results runs/base runs/sft runs/seq_kd runs/logit_kd runs/teacher --compare-to runs/base
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from llm_evals.compare import compare_runs
from llm_evals.runner import read_jsonl


def _load(path: Path, name: str) -> dict:
    f = path / name
    return json.loads(f.read_text()) if f.exists() else {}


def collect(run_dirs: list[Path]) -> list[dict]:
    rows = []
    for d in run_dirs:
        s, g, t = _load(d, "summary.json"), _load(d, "generation.json"), _load(d, "train_summary.json")
        if not s:
            raise FileNotFoundError(f"{d}/summary.json missing; score the run with `llm-evals sql` first")
        rows.append({
            "run": d.name, "model": g.get("model", "?") + (" + LoRA" if g.get("adapter") else "")
            + (" (4-bit)" if g.get("load_in_4bit") else ""),
            "n": s["n_scored"], "exec_acc": s["execution_accuracy"], "exact_match": s["exact_match"],
            "valid_sql": s["valid_sql_rate"],
            "gpu_s_per_1k": g.get("seconds_per_query", float("nan")) * 1000,
            "trainable_params": t.get("params_trainable"), "train_minutes": (t.get("wall_time_s") or 0) / 60 or None,
        })
    return rows


def to_markdown(rows: list[dict], comparisons: dict[str, str] | None = None) -> str:
    out = ["| Run | Model | Exec. acc. | Exact match | Valid SQL | GPU-s / 1k queries | Trainable params | Train time |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        tp = f"{r['trainable_params'] / 1e6:.1f}M" if r["trainable_params"] else "–"
        tt = f"{r['train_minutes']:.0f} min" if r["train_minutes"] else "–"
        out.append(f"| {r['run']} | {r['model']} | {r['exec_acc']:.1%} | {r['exact_match']:.1%} | {r['valid_sql']:.1%} "
                   f"| {r['gpu_s_per_1k']:.0f} | {tp} | {tt} |")
    if comparisons:
        out += ["", *[f"- **{k}:** {v}" for k, v in comparisons.items()]]
    n = {r["n"] for r in rows}
    out += ["", f"Spider dev, {'/'.join(map(str, sorted(n)))} questions, execution accuracy on the original databases."]
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--compare-to", type=Path, help="baseline run; each other run gets a McNemar test against it")
    p.add_argument("--out", type=Path, default=Path("RESULTS.md"))
    a = p.parse_args()
    rows = collect(a.runs)
    comparisons = {}
    if a.compare_to:
        def load(d: Path):
            return {r["id"]: r["exec_correct"] for r in read_jsonl(d / "results.jsonl")}
        base = load(a.compare_to)
        for d in a.runs:
            if d.resolve() != a.compare_to.resolve():
                comparisons[f"{d.name} vs {a.compare_to.name}"] = compare_runs(base, load(d)).summary()
    md = to_markdown(rows, comparisons)
    a.out.write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
