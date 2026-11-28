# distillation

Making a small model behave like a big one. This folder has the knowledge-distillation (KD) losses written out
by hand, plus the two practical ways to distill an LLM on a free 16 GB T4:

- **Sequence-level KD**: the teacher writes the training data, and the student does ordinary fine-tuning on it.
- **Logit-level KD**: the student learns the teacher's whole next-token distribution, not just its chosen token.
  The teacher's top-k log-probs are cached first, so teacher and student never have to share the GPU.

Default pair: **Qwen2.5-Coder-7B-Instruct** (teacher, 4-bit) → **Qwen2.5-Coder-0.5B-Instruct** or **1.5B** (student).
Both are Apache-2.0 and share a tokenizer. Everything is configurable.

## The idea

A model trained only on ground-truth tokens learns "the answer is `SELECT`". A model trained on the teacher's
distribution also learns "`SELECT` 0.82, `WITH` 0.11, `INSERT` 0.01…". That's much richer signal per token,
and it's where most of distillation's gains come from (Hinton et al., 2015).

With student logits $z_s$, teacher logits $z_t$ and temperature $T$, write $p = \mathrm{softmax}(z/T)$:

**Forward KL**, the classic choice. It's "mean-seeking": the student tries to cover everything the teacher considers plausible.

$$\mathcal{L}_{KD} = T^2 \cdot \mathrm{KL}(p_t \,\|\, p_s) = T^2 \sum_v p_t(v)\,\big(\log p_t(v) - \log p_s(v)\big)$$

**Reverse KL** is "mode-seeking": the student is penalised for putting mass where the teacher doesn't, so it concentrates on
the teacher's main modes. MiniLLM (Gu et al., 2023) argues this suits small generative students, which can't cover everything.

$$\mathrm{KL}(p_s \,\|\, p_t) = \sum_v p_s(v)\,\big(\log p_s(v) - \log p_t(v)\big)$$

**Why $T^2$?** The gradient of the softened KL with respect to the logits is $(p_s - p_t)/T$, and for large $T$ that difference itself
shrinks like $1/T$. So without the $T^2$ factor, raising the temperature would quietly shrink the KD gradient
(by about $1/T^2$) and change your effective learning rate. `tests/test_losses.py` checks this numerically.

**Final objective.** $\alpha = 1$ is plain SFT, and $\alpha = 0$ is pure distillation:

$$\mathcal{L} = \alpha \cdot \mathrm{CE}(y, p_s) + (1-\alpha)\cdot\mathcal{L}_{KD}$$

All of it is in [`src/kd_lab/losses.py`](src/kd_lab/losses.py), in plain PyTorch with comments.

## Sequence-level vs logit-level

| | Sequence-level ([Kim & Rush, 2016](https://arxiv.org/abs/1606.07947)) | Logit-level |
|---|---|---|
| What the student sees | Teacher-written text | The teacher's probability for (top-k) tokens at every position |
| Needs the same tokenizer? | No, just text | Yes |
| Cost | Teacher *generates* once | Teacher does one *forward pass* per example (cheaper than generating) |
| Training | Ordinary SFT | CE + KL against cached targets |
| Script | `kd-generate` | `kd-cache`, then `kd-train` |

They combine: generate (and filter) data with the teacher, cache the teacher's logits *on that data*, then train with both.

**The filter matters.** Sequence-level KD copies the teacher's mistakes too. `kd-generate --filter module:function`
keeps only the outputs that pass a check. For text-to-SQL, the case study plugs in "the SQL runs and returns the gold
result", which turns "copy the teacher" into "copy the teacher when it's right".

## Why cache only the top-k?

Storing the full distribution costs 151,665 fp16 values, about 300 KB, **per token**. Storing the top-20 ids and log-probs costs
120 bytes. Most of the teacher's mass on code tokens sits in its top few candidates, so you keep nearly all of the signal at
about 1/2500 of the size. It also means training needs only the student on the GPU.

You still have to decide what to do about the probability outside the top-k. There are two variants (`--kd-variant`):

- **`renorm` (default):** renormalise the teacher over its top-k, $q = \mathrm{softmax}(\log p_t^{(k)} / T)$, and compare against the
  student's *full-vocab* log-probs at those ids. This works at any temperature, because dividing log-probs by $T$ and
  renormalising gives exactly $\mathrm{softmax}(z_t/T)$ restricted to the top-k. It also nudges the student to put no mass outside the
  teacher's top-k.
- **`rest`:** keep an explicit "everything else" bucket ($k+1$ outcomes). This is the exact KL between the two distributions
  coarsened to (top-k, rest), so it doesn't pretend the tail is zero. But the tail's shape at another temperature is unknown,
  so it's **T = 1 only**.

I default to `renorm` because it supports temperature and it's what most top-k distillation code does. Use `rest` when
the teacher is often uncertain (a fat tail), and compare.

With $k = V$, both reduce exactly to the dense KL. That's tested too.

## The vocabulary gotcha

Same tokenizer doesn't mean same logit shape:

| | Logit columns |
|---|---|
| Tokenizer (real tokens) | **151,665** |
| Qwen2.5-Coder-0.5B / 1.5B | 151,936 |
| Qwen2.5-Coder-7B | 152,064 |

The extra columns are padding for hardware efficiency. The tokenizer never produces those ids, and their weights are
untrained. Take a softmax over them and you leak probability into tokens that don't exist; compare teacher and student
element-wise and the shapes don't even match. The fix ([`vocab.py`](src/kd_lab/vocab.py)) is to slice every logit tensor to
`len(tokenizer)` before softmax or top-k. Token ids are identical across the family, so column *i* means the same token in both
models. The cache records the vocab size, and the trainer refuses a cache built with a different tokenizer, or one whose
token ids don't match the training file.

## Setup

```bash
cd distillation
uv sync                 # CPU torch from the PyTorch CPU index, for local dev and tests
uv run pytest -q        # 36 tests, ~15 s on CPU; downloads a 4 MB tiny model once
```

On Colab or Kaggle (T4): `pip install -e ".[gpu]"`. That uses the preinstalled CUDA torch and adds bitsandbytes for 4-bit.

Without uv: `pip install --index-url https://download.pytorch.org/whl/cpu torch` and then `pip install -e .`.

## Run order (T4 notebooks)

| Step | Notebook | Command |
|---|---|---|
| 1. Teacher writes data (optional, sequence-level) | [`01_teacher_generate_t4`](notebooks/01_teacher_generate_t4.ipynb) | `kd-generate --model … --load-in-4bit --input prompts.jsonl --output teacher_sft.jsonl [--filter mod:fn]` |
| 2. Cache teacher top-k | [`02_cache_teacher_logits_t4`](notebooks/02_cache_teacher_logits_t4.ipynb) | `kd-cache --model … --load-in-4bit --input train.jsonl --output-dir cache/ --top-k 20` |
| 3. Train the student | [`03_train_student_kd_t4`](notebooks/03_train_student_kd_t4.ipynb) | `kd-train --student … --data train.jsonl --cache-dir cache/ --alpha 0.5 --temperature 1.0` |

Data format, in every file: `{"messages": [{"role": "system"|"user"|"assistant", "content": "..."}], ...extra keys}`. This is the same
format as the `fine-tuning/` folder. Prompts for step 1 leave out the final assistant turn.

Each notebook has a rough T4 memory and runtime note. Those are estimates, not measurements, so time a `--limit` or `--max-steps` run first.

## Layout

```
src/kd_lab/
  losses.py                 dense KL (forward/reverse, T²), sparse top-k KL (renorm / rest), CE, combined loss
  vocab.py                  real-vocab slicing and tokenizer checks
  data.py                   JSONL I/O, chat tokenization (single source of truth), batching and completion masks
  cache.py                  sharded safetensors cache + manifest, random-access reader
  models.py                 T4-friendly loading: fp16, SDPA attention, optional 4-bit NF4
  generate_teacher_data.py  kd-generate   (sequence-level KD)
  cache_teacher_logits.py   kd-cache      (teacher top-k log-probs)
  train_kd.py               kd-train      (LoRA student, CE + KD, explicit training loop)
tests/                      loss math, vocab alignment, cache round-trip, end-to-end CPU smoke test
notebooks/                  three Colab/Kaggle T4 notebooks
```

## Results

**Fill in after your runs.** Same student, data and eval set, with only the objective changed. Measure with the `evals/` folder
(the case study wires up text-to-SQL execution accuracy).

| Student | Objective | α | T | Variant | Eval metric | Notes |
|---|---|---|---|---|---|---|
| 0.5B | SFT on gold only | 1.0 | – | – | | |
| 0.5B | Sequence-level KD (filtered teacher data) | 1.0 | – | – | | |
| 0.5B | Logit-level KD, forward | 0.5 | 1.0 | renorm | | |
| 0.5B | Logit-level KD, forward | 0.5 | 2.0 | renorm | | |
| 0.5B | Logit-level KD, reverse | 0.5 | 1.0 | renorm | | |
| 0.5B | Logit-level KD, forward | 0.5 | 1.0 | rest | | |
| 7B teacher | (reference, 4-bit) | – | – | – | | |

## References

- Hinton, Vinyals, Dean. *Distilling the Knowledge in a Neural Network*, 2015. <https://arxiv.org/abs/1503.02531>
- Kim, Rush. *Sequence-Level Knowledge Distillation*, EMNLP 2016. <https://arxiv.org/abs/1606.07947>
- Gu, Dong, Wei, Huang. *MiniLLM: Knowledge Distillation of Large Language Models*, 2023 (ICLR 2024). <https://arxiv.org/abs/2306.08543>
