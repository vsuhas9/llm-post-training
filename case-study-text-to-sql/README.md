# case-study-text-to-sql

**Can a 0.5B model write SQL nearly as well as a 7B one, if the 7B model teaches it?**

This is where the other three folders come together. One task, one eval set and one prompt format are
used throughout, with each technique added one at a time so every gain can be attributed:

```
                       Spider train (7k questions)
                                 │
         ┌───────────────────────┼────────────────────────┐
         ▼                       ▼                        ▼
   gold SQL answers       7B teacher answers        7B teacher top-20
         │               kept only if correct        log-probs per token
         │                (execution filter)         (cached on disk)
         ▼                       ▼                        ▼
   ① SFT (QLoRA)         ② sequence-level KD       ③ logit-level KD
   fine-tuning/         distillation/ + fine-tuning/   distillation/
         └───────────────────────┼────────────────────────┘
                                 ▼
                 Spider dev (1,034 questions): evals/
        execution accuracy · paired McNemar tests · LLM judge on the hard cases
```

| Run | What changes vs. the one before | Folder |
|---|---|---|
| `base` | Qwen2.5-Coder-0.5B-Instruct, zero-shot | |
| `sft` | QLoRA on Spider's human-written SQL | `fine-tuning/` |
| `seq_kd` | same recipe, but trained on the **teacher's** answers, keeping only the ones that execute correctly | `distillation/` → `fine-tuning/` |
| `logit_kd` | same data as `sft`, plus a KL term toward the teacher's next-token distribution | `distillation/` |
| `teacher` | Qwen2.5-Coder-7B-Instruct in 4-bit, zero-shot: the ceiling | |

Three things keep the comparison fair:

- **Same prompt everywhere.** [`prompts.py`](src/sql_case/prompts.py): system instruction, `CREATE TABLE`
  statements with 3 sample rows per table, then the question.
- **Same training recipe.** LoRA r=16, α=32, all attention and MLP projections, lr 2e-4 cosine with 3% warmup,
  effective batch 16, 1 epoch, max length 1024, 4-bit base on a T4. `logit_kd` differs from `sft` *only* in the
  loss: α·CE + (1−α)·KL with α=0.5.
- **Paired significance tests.** Every run is compared with `sft` on the same 1,034 questions with McNemar's
  test, because a 1-point gain on this set is often noise.

## Results

> **Not run yet.** The pipeline has been tested end to end on CPU with a tiny random model, which checks that
> it runs, not how good it is. The table below gets filled from `RESULTS.md` once the T4 notebooks have been run.

| Run | Model | Exec. acc. | Exact match | Valid SQL | GPU-s / 1k queries | Trainable params | Train time |
|---|---|---|---|---|---|---|---|
| base | 0.5B | | | | | – | – |
| sft | 0.5B + LoRA | | | | | | |
| seq_kd | 0.5B + LoRA | | | | | | |
| logit_kd | 0.5B + LoRA | | | | | | |
| teacher | 7B (4-bit) | | | | | – | – |

Also worth reporting once it's run:
- the seq-KD **keep rate**: how often the teacher's SQL was right on train (`seq_kd.jsonl.stats.json`)
- the **error breakdown** per run (`syntax_error`, `unknown_column`, `wrong_result`, …), from `llm-evals sql`
- **judge vs. your labels** on ~100 execution mismatches (Cohen's κ), from notebook 5

## Run it

On a free Colab or Kaggle T4, run the notebooks in order. Each one mounts Google Drive and saves there,
so a disconnect doesn't lose work.

| Notebook | Does | Rough T4 time (estimate) |
|---|---|---|
| [`01_baselines_t4`](notebooks/01_baselines_t4.ipynb) | builds the data files; base student + 4-bit teacher on dev | ~1 h |
| [`02_sft_t4`](notebooks/02_sft_t4.ipynb) | QLoRA on gold SQL, then scoring | ~1–2 h |
| [`03_seq_kd_t4`](notebooks/03_seq_kd_t4.ipynb) | teacher answers + execution filter, then QLoRA | ~2–3 h |
| [`04_logit_kd_t4`](notebooks/04_logit_kd_t4.ipynb) | cache teacher top-20 log-probs, then KD training | ~2–3 h |
| [`05_judge_and_results`](notebooks/05_judge_and_results.ipynb) | results table, LLM judge on mismatches, labelling export | ~1 h |

The times are guesses for planning a session, not measurements. If a free session is too short, every
generation and caching command takes `--limit`. Use the same limit for all runs so they stay comparable.

The same steps on any machine with a GPU:

```bash
pip install -e ../evals -e ../fine-tuning -e ../distillation -e ".[gpu]"
sql-case-data --out data
sql-case-infer --model Qwen/Qwen2.5-Coder-0.5B-Instruct --out runs/base
llm-evals sql runs/base/predictions.jsonl --out runs/base
lora-lab-train --config ../fine-tuning/configs/qwen_coder_0.5b_t4.yaml --train-file data/sft_gold.jsonl --output-dir outputs/sft
kd-generate --model Qwen/Qwen2.5-Coder-7B-Instruct --load-in-4bit --input data/prompts_train.jsonl \
            --output data/seq_kd.jsonl --filter sql_case.filters:keep_if_correct
kd-cache --model Qwen/Qwen2.5-Coder-7B-Instruct --load-in-4bit --input data/sft_gold.jsonl --output-dir data/teacher_cache
kd-train --student Qwen/Qwen2.5-Coder-0.5B-Instruct --data data/sft_gold.jsonl --cache-dir data/teacher_cache --output-dir outputs/logit_kd
sql-case-results runs/base runs/sft runs/seq_kd runs/logit_kd runs/teacher --compare-to runs/sft
```

## Tests

```bash
uv sync --extra train      # CPU torch + the three sibling folders
uv run pytest              # 5 tests; the end-to-end one takes ~45 s
```

[`test_pipeline_e2e.py`](tests/test_pipeline_e2e.py) runs **every stage** on a miniature Spider database with
`hf-internal-testing/tiny-random-LlamaForCausalLM`:
data → SFT → teacher generation with the execution filter → logit cache → KD training → inference with each
adapter → scoring → results table with McNemar tests.

## Layout

```
src/sql_case/
  prompts.py   the one prompt format (schema DDL + sample rows + question)
  data.py      Spider → sft_gold.jsonl, prompts_train.jsonl, eval_dev.jsonl
  infer.py     batched greedy generation with any model/adapter/4-bit; records timing
  filters.py   keep_if_correct / keep_if_valid for kd-generate
  results.py   runs → RESULTS.md table + McNemar comparisons
notebooks/     01–05, T4
tests/         unit tests + the CPU end-to-end pipeline test
```

## Caveats

- Execution accuracy runs on Spider's original databases only, so it slightly overestimates true
  equivalence (see `evals/README.md`).
- Spider's train and dev sets use different databases, so this measures generalisation to unseen schemas,
  which is the hard part. Expect bigger gains on the error types that are about SQL itself
  (syntax, aggregation) than on the ones that are about understanding a new schema.
- One epoch, one seed. Differences that McNemar calls not significant should be reported as "no clear difference".
