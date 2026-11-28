# evals

Every other folder in this repo makes a claim like "the distilled model is better". This folder is
how those claims get checked. It's a small, tested toolkit (`llm-evals`) with four parts:

1. **Text-to-SQL execution accuracy:** run the predicted and reference SQL on the real database
   and compare the results.
2. **LLM-as-a-judge:** rubric-based pointwise scoring and pairwise comparison, with any
   OpenAI-compatible server or a local Hugging Face model as the judge.
3. **Judge calibration:** how much does the judge agree with *you*? Cohen's kappa with bootstrap
   confidence intervals, plus checks for position and verbosity bias.
4. **Run comparison:** a paired significance test between two runs, plus a list of every item that
   flipped. This answers "is the new model actually better, or is that noise?"

The base install only depends on `httpx`. The Hugging Face judge backend is an optional extra.

## Setup

```bash
cd evals
uv sync                 # or: pip install -e .
uv run pytest           # 30 tests, all on CPU, under a second
uv run llm-evals spider-download   # ~200 MB, checksum-verified
```

## 1. Execution accuracy

Comparing SQL strings is far too strict: `SELECT name FROM singer` and `SELECT T1.name FROM singer AS T1`
are the same query. So the main metric is **execution accuracy**: execute both queries and compare
what they return. The rules follow the usual Spider convention:

- results are compared as **multisets** of rows, so duplicates count and `DISTINCT` matters
- **row order only matters when the reference has `ORDER BY`**
- **column order doesn't matter** (`SELECT a, b` vs `SELECT b, a`)
- floats are rounded to 6 places before comparing
- the database is opened **read-only**, and queries time out (default 10 s), so a predicted
  `DELETE` or a runaway recursive CTE can't hurt anything

```bash
uv run llm-evals sql predictions.jsonl --out runs/base
```

```
| Run  | N    | Execution acc. | Exact match | Valid SQL |
|------|------|----------------|-------------|-----------|
| base | 1034 | ...            | ...         | ...       |

errors: wrong_result=…, unknown_column=…, syntax_error=…
```

Predictions are JSONL with `id`, `db_id`, `gold_sql`, and either `pred_sql` or the raw model `response`.
If only `response` is given, the SQL is pulled out of a fenced block or from the first `SELECT`.
See [`examples/predictions.example.jsonl`](examples/predictions.example.jsonl).

Two sanity checks on the full Spider dev set (1,034 questions):

| Check | Result |
|---|---|
| Every gold query scored against itself | 100% execution accuracy, all 1,034 gold queries execute |
| A "model" that always answers `SELECT count(*) FROM <first table>` | 2.4% |

**Caveat:** one database can't prove two queries are equivalent, because a wrong query can return the right
rows by luck. Spider's official "test-suite" evaluation runs on several database variants to catch that.
This harness uses only the original database, so its numbers are a slight overestimate.
**Exact match** here is a *normalised* string match (case, whitespace and quotes made uniform). It isn't
Spider's component-wise exact-set-match. It's useful as a secondary signal, not as the headline.

## 2. LLM-as-a-judge

Execution can't settle everything. It can't grade an explanation, and it can't decide whether
`ORDER BY` was really needed. That's where a judge comes in.

```python
from llm_evals.judge import OpenAICompatibleBackend, PointwiseJudge, PairwiseJudge, SQL_EQUIVALENCE, PAIRWISE_SQL

backend = OpenAICompatibleBackend("qwen2.5:7b", base_url="http://localhost:11434/v1")   # Ollama, vLLM, any API
judge = PointwiseJudge(backend, SQL_EQUIVALENCE)
result = judge.judge(schema=ddl, question=q, gold_sql=gold, pred_sql=pred)
result.label, result.score, result.reasoning     # "equivalent", 1.0, "..."
```

Here's how the judges are designed:

- **The output is structured.** The judge reasons first, then ends with a small JSON verdict. If that
  JSON can't be parsed, the result is marked `parsed=False` instead of being guessed. Unparseable
  verdicts are a quality signal in their own right.
- **Rubrics define every score level.** See [`rubrics.py`](src/llm_evals/judge/rubrics.py):
  `sql_equivalence` (binary), `sql_explanation_quality` (1–5), and `pairwise_sql`. Each one is a
  template plus an interpreter, so writing a new one takes a few lines.
- **Pairwise judging runs twice, with A and B swapped.** If the verdict flips with the order, the
  judge was reacting to position rather than quality. That comparison is recorded as a tie, with
  `position_consistent=False`.
- **Temperature defaults to 0** for repeatability.

The same is available from the command line:

```bash
uv run llm-evals judge items.jsonl --rubric sql_equivalence --model qwen2.5:7b --out judged.jsonl
```

To run the judge on a free GPU instead, use [`notebooks/judge_calibration_t4.ipynb`](notebooks/judge_calibration_t4.ipynb).
It loads a 7B judge in 4-bit on a Colab or Kaggle T4.

## 3. Calibrating the judge

A judge is only useful if it agrees with a careful human. So label about 100 items yourself, then measure:

```bash
uv run llm-evals agreement human_labels.jsonl judged.jsonl
# n=100  agreement=…  kappa=… (95% CI …–…, substantial)
```

Use **Cohen's kappa**, not raw agreement. If 80% of answers are correct, a judge that always says
"correct" agrees 80% of the time while knowing nothing. Kappa corrects for chance:

$$\kappa = \frac{p_o - p_e}{1 - p_e}$$

Here $p_o$ is the observed agreement and $p_e$ is the agreement expected by chance from each rater's label
frequencies. On that lazy judge, κ = 0. For 1–5 scores, use `--weights quadratic`, so being off by one
counts less than being off by four.

The [`bias`](src/llm_evals/bias.py) module covers three known judge biases:

| Bias | Check |
|---|---|
| Position | Share of pairwise verdicts that survive swapping A and B |
| Verbosity | Spearman correlation between response length and score, *within* each human label |
| Self-preference | Judge pass rate minus reference pass rate, per source model. Do judges go easy on their own family? |

## 4. Comparing runs

```bash
uv run llm-evals compare runs/base/results.jsonl runs/sft/results.jsonl
# A 61.2% → B 64.0% (+2.8%) on 1034 items; 71 improved, 42 regressed; McNemar p=0.008 (significant at 0.05)
```

*(The line above shows the output format only. These aren't real results.)*

Both runs score the same questions, so the right test is a **paired** one. McNemar's test looks only at
the items where the two runs disagree. On a 1,000-item set, a +1-point "gain" is often noise. The command
prints the regressions and improvements by id, and reading those is usually more useful than the p-value.

## Layout

```
src/llm_evals/
  sql/execution.py    run queries read-only with a timeout, compare results
  sql/normalize.py    normalised exact match, SQL extraction from model output
  sql/spider.py       download + verify Spider, load splits, schema → prompt (CREATE TABLE + sample rows)
  judge/              backends (OpenAI-compatible, Hugging Face, scripted), rubrics, pointwise/pairwise judges
  agreement.py        Cohen's kappa (unweighted / linear / quadratic), confusion matrix, bootstrap CI
  bias.py             position, verbosity, self-preference
  compare.py          McNemar exact test, flipped items
  runner.py, cli.py   scoring files and the `llm-evals` command
tests/                30 tests, including read-only and timeout safety
notebooks/            judge_calibration_t4.ipynb
examples/             file formats
```

## References

- Yu et al., *Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task*, EMNLP 2018. Data under CC BY-SA 4.0.
- Zhong, Yu, Klein, *Semantic Evaluation for Text-to-SQL with Distilled Test Suites*, EMNLP 2020: why single-database execution accuracy is an overestimate.
- Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*, NeurIPS 2023: position, verbosity and self-enhancement bias.
- Cohen, *A Coefficient of Agreement for Nominal Scales*, 1960. McNemar, *Note on the sampling error of the difference between correlated proportions*, 1947.
