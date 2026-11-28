# fine-tuning

LoRA written from scratch in plain PyTorch (and tested against PEFT), plus a small, configurable
LoRA/QLoRA supervised fine-tuning pipeline that fits a 0.5B–1.5B model on a single free T4.

This folder is standalone. It has its own package (`lora_lab`), tests, configs and notebook.

## LoRA and QLoRA in one minute

Full fine-tuning updates every weight. LoRA ([Hu et al., 2021](https://arxiv.org/abs/2106.09685))
freezes the pretrained weight matrix $W \in \mathbb{R}^{d_{out} \times d_{in}}$ and learns a low-rank
update instead:

$$h = Wx + \frac{\alpha}{r} BAx, \qquad A \in \mathbb{R}^{r \times d_{in}},\; B \in \mathbb{R}^{d_{out} \times r},\; r \ll d$$

- $A$ starts random and $B$ starts at zero, so training begins from exactly the pretrained model.
- Only $A$ and $B$ are trained. For a 4096×4096 projection with $r = 16$, that's 131k parameters instead of 16.8M.
- $\alpha / r$ scales the update. Keeping $\alpha = 2r$ while sweeping $r$ holds that scale constant.
- After training, $BA$ can be folded into $W$ ("merging"), so inference costs nothing extra.

QLoRA ([Dettmers et al., 2023](https://arxiv.org/abs/2305.14314)) does the same on top of a base model
stored in 4-bit NF4, with paged 8-bit optimiser states. The frozen weights shrink about 4×, which is
what makes 1B-class models comfortable on a 16 GB card.

## What's here

```
src/lora_lab/
  lora.py      LoRA from scratch: LoRALinear, inject_lora, merge_lora / unmerge_lora, count_parameters
  data.py      JSONL loading, chat-template rendering, completion-only label masking, collator
  config.py    SFTConfig dataclass, loaded from YAML (unknown keys are rejected)
  train.py     QLoRA on GPU / plain LoRA on CPU with transformers + peft; save, summarise, merge
  cli.py       lora-lab-train and lora-lab-sweep
configs/
  qwen_coder_0.5b_t4.yaml   T4 defaults for Qwen2.5-Coder-0.5B-Instruct
  tiny_cpu.yaml             tiny random model for smoke tests
examples/toy_sft.jsonl      six text-to-SQL conversations, only for checking the pipeline runs
notebooks/sft_qlora_t4.ipynb   Colab / Kaggle T4 walkthrough
scripts/                    train_sft.py, rank_sweep.py (same as the CLI entry points)
tests/                      run on CPU in about 20 seconds
```

`lora.py` is the teaching version: it's what the tests compare against PEFT. The training pipeline
uses PEFT itself, since that's what you'd use in practice (4-bit layers, saving and loading adapters).

## Setup

With [uv](https://docs.astral.sh/uv/) (installs CPU-only PyTorch, enough for the tests):

```bash
cd fine-tuning
uv sync
uv run pytest -q
```

With pip:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or your CUDA build
pip install -e ".[gpu]"      # drop [gpu] if you don't need QLoRA / bitsandbytes
pip install pytest && pytest -q
```

## The tests

| Test file | What it checks |
|---|---|
| `test_lora_vs_peft.py` | Given the same A and B, the from-scratch LoRA and PEFT give identical logits. A fresh adapter is an exact no-op. Merged weights equal $W + \frac{\alpha}{r}BA$ and match PEFT's merge. Unmerge restores $W$. Only LoRA parameters get gradients. Trainable-parameter counts match. |
| `test_masking.py` | Only assistant tokens get labels, across multi-turn chats and two different chat templates. Truncated examples with no answer left are dropped. Padding is ignored by the loss. |
| `test_smoke_train.py` | Real optimiser steps on a tiny model: the adapter, merged model and `run_summary.json` are written. The CLI works. The rank sweep records each rank. Bad config keys fail loudly. |

The tests use `hf-internal-testing/tiny-random-LlamaForCausalLM` (about 1M parameters, random weights),
so they check mechanics, not quality.

## Training data format

JSONL, one conversation per line, with at least one assistant turn:

```json
{"messages": [
  {"role": "system", "content": "You translate questions into SQLite queries. Reply with SQL only."},
  {"role": "user", "content": "Schema: ...\n\nQuestion: How many singers do we have?"},
  {"role": "assistant", "content": "SELECT count(*) FROM singer;"}
]}
```

Each conversation is rendered with the model's own chat template and tokenized once. Labels are `-100`
everywhere except inside assistant replies (including the end-of-turn token, so the model learns
to stop). Multi-turn conversations train on every assistant turn.

## Training on a free T4

Open [`notebooks/sft_qlora_t4.ipynb`](notebooks/sft_qlora_t4.ipynb) in Colab or Kaggle with a T4, or
from a terminal on a GPU machine:

```bash
pip install -e ".[gpu]"
lora-lab-train --config configs/qwen_coder_0.5b_t4.yaml --train-file path/to/train.jsonl
# outputs/sft-qwen-coder-0.5b/adapter/          LoRA adapter + tokenizer
# outputs/sft-qwen-coder-0.5b/run_summary.json  loss, steps, params, wall time, peak GPU memory
```

Any config field can live in the YAML. `--model-name`, `--train-file`, `--eval-file`,
`--output-dir`, `--max-steps`, `--quantization`, `--lora-r` and `--merge` can also be set on the
command line.

T4 notes:

- **fp16, not bf16.** The T4 (compute capability 7.5) has no bf16 support, so compute runs in fp16
  and the trainable adapter weights are kept in fp32 for the gradient scaler.
- **No FlashAttention 2.** Attention uses PyTorch's SDPA.
- **4-bit NF4 with double quantisation and a paged 8-bit AdamW** keep memory low. Gradient
  checkpointing is on by default; turn it off if you have headroom and want speed.
- For **Qwen2.5-Coder-1.5B**, set `model_name` and drop `per_device_train_batch_size` to 2 if you run
  out of memory. Raise `gradient_accumulation_steps` to keep the effective batch size.
- **Merging** needs the base model in fp16, not 4-bit. `merge_adapter()` reloads it and folds the
  adapter in.

## Rank sweep

```bash
lora-lab-sweep --config configs/qwen_coder_0.5b_t4.yaml --train-file path/to/train.jsonl --ranks 8 16 64
```

This trains once per rank with $\alpha = 2r$ (pass `--fixed-alpha` to keep α constant instead), and
writes `rank_sweep.json`.

**Fill in after your run.** These numbers come from running the sweep on a T4; none have been recorded yet.

| r | α | trainable params | % of model | train loss | eval loss | wall time | peak GPU memory |
|---|---|---|---|---|---|---|---|
| 8 | 16 | | | | | | |
| 16 | 32 | | | | | | |
| 64 | 128 | | | | | | |

Model: `Qwen/Qwen2.5-Coder-0.5B-Instruct`, dataset: ___, epochs: ___, effective batch size: ___

## Using it from Python

```python
from lora_lab import load_config
from lora_lab.train import train, merge_adapter

cfg = load_config("configs/qwen_coder_0.5b_t4.yaml", train_file="train.jsonl", output_dir="outputs/run1")
summary = train(cfg)  # dict, also saved to outputs/run1/run_summary.json
merge_adapter(cfg.model_name, summary["adapter_dir"], "outputs/run1/merged")
```

## References

- Edward J. Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* 2021. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- Tim Dettmers et al. *QLoRA: Efficient Finetuning of Quantized LLMs.* 2023. [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
