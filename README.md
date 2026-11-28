# llm-post-training

Fine-tuning, distillation and evaluation for small language models, each built from first
principles, tested, and runnable on a free T4 GPU.

Each folder stands alone, with its own README, setup and tests. Pick the one you care about.
The case study then uses all of them to answer one concrete question:
**how much of a 7B model's text-to-SQL ability can you distil into a 0.5B model?**

| Folder | What's in it | Highlights |
|---|---|---|
| [`evals/`](evals) | `llm-evals`: text-to-SQL execution accuracy, LLM-as-a-judge, judge calibration, run comparison | Read-only sandboxed SQL execution; pairwise judging with position-swap; Cohen's κ with bootstrap CIs; McNemar tests; checks for position, verbosity and self-preference bias |
| [`fine-tuning/`](fine-tuning) | `lora-lab`: LoRA from scratch, plus LoRA/QLoRA SFT | From-scratch LoRA tested to match PEFT exactly (outputs, merged weights, gradients); assistant-only loss masking; rank sweeps; QLoRA on a T4 |
| [`distillation/`](distillation) | `kd-lab`: KD losses from scratch, sequence-level KD, logit-level KD | Forward/reverse KL with T² scaling; sparse top-k KL from cached teacher log-probs, so teacher and student never share the GPU; handles Qwen's padded-vocab mismatch |
| [`case-study-text-to-sql/`](case-study-text-to-sql) | The three above, applied to Spider: base → SFT → seq-KD → logit-KD vs the 7B teacher | Same prompt and training recipe everywhere, so each gain can be attributed; execution-filtered teacher data; paired significance tests |

## How the pieces fit

```
fine-tuning/ ──┐
               ├──▶ case-study-text-to-sql/ ──▶ evals/ ──▶ results table
distillation/ ─┘         (one task, one prompt, one eval set)
```

- **Fine-tuning** is the control: does training on gold answers help at all?
- **Distillation** adds the teacher, in two forms. Sequence-level KD uses the teacher's answers
  (kept only if they execute correctly). Logit-level KD uses its full next-token distribution.
- **Evals** decides what "better" means: execution accuracy as the headline, paired tests so noise
  isn't reported as a win, and an LLM judge (checked against human labels) for the cases execution
  can't settle.

## Status

All four folders are tested on CPU, 87 tests in total. That includes an end-to-end run of the whole case study with a
tiny random model, to check the plumbing:

```bash
cd evals && uv sync && uv run pytest                                   # 30 tests
cd fine-tuning && uv sync && uv run pytest                             # 16 tests
cd distillation && uv sync && uv run pytest                            # 36 tests
cd case-study-text-to-sql && uv sync --extra train && uv run pytest    # 5 tests, incl. end-to-end
```

The real runs (Qwen2.5-Coder 0.5B student, 7B teacher, Spider) happen in the T4 notebooks in each folder.
**Results tables are filled in only from those runs.** Until then, they're marked as not run.

## Hardware

Everything targets a single 16 GB T4 (free on Colab and Kaggle). That means fp16 rather than bf16, no FlashAttention 2,
4-bit NF4 for the 7B teacher and for QLoRA, and cached teacher logits so only one model sits on the GPU at a time.
On a newer GPU, switch the dtype to bf16 and raise the batch sizes.

## Data and models

- [Spider](https://yale-lily.github.io/spider) (Yu et al., 2018), CC BY-SA 4.0. Downloaded and checksum-verified by `llm-evals spider-download`.
- [Qwen2.5-Coder](https://huggingface.co/Qwen) 0.5B / 1.5B / 7B Instruct, Apache-2.0.

## License

[MIT](LICENSE)
