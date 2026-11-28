"""On-disk format for cached teacher top-k log-probs.

    <cache_dir>/
      manifest.json
      shard-00000.safetensors
      shard-00001.safetensors
      ...

Each shard holds a contiguous run of examples, flattened and concatenated:

    topk_ids         int32   (T, k)   teacher's top-k token ids, one row per completion token
    topk_logprobs    float16 (T, k)   their log-probs (temperature 1, full real vocab)
    input_ids        int32   (S,)     every example's full token sequence, concatenated
    token_offsets    int64   (n+1,)   example i's rows are topk_*[token_offsets[i]:token_offsets[i+1]]
    input_offsets    int64   (n+1,)   example i's ids are input_ids[input_offsets[i]:input_offsets[i+1]]
    prompt_lens      int32   (n,)

Rows are in sequence order: row r of example i is the teacher's prediction for
completion token r (that is, the logits at position prompt_len - 1 + r).

The manifest records the teacher, k, vocab size, max_length and a hash of the
tokenizer + chat template. The trainer refuses a cache built with a different
tokenizer, and checks each example's input_ids against what it tokenizes itself.

Size: 20 ids * 4 B + 20 logprobs * 2 B = 120 B per completion token, so ~120 MB
per million completion tokens. A full-vocab fp16 cache would be ~300 KB per token.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

MANIFEST = "manifest.json"
FORMAT_VERSION = 1


def tokenizer_fingerprint(tokenizer) -> str:
    vocab = sorted(tokenizer.get_vocab().items())
    h = hashlib.sha256(json.dumps(vocab).encode())
    h.update(json.dumps(tokenizer.chat_template).encode())  # str, dict or None
    return h.hexdigest()[:16]


@dataclass
class CachedExample:
    input_ids: np.ndarray  # (S_i,)
    prompt_len: int
    topk_ids: np.ndarray  # (T_i, k) int32
    topk_logprobs: np.ndarray  # (T_i, k) float16


class ShardWriter:
    def __init__(self, cache_dir: str | Path, shard_size: int, meta: dict):
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.shard_size = shard_size
        self.meta = dict(meta)
        self.shards: list[dict] = []
        self._buf: list[CachedExample] = []
        self._n = 0

    def add(self, ex: CachedExample) -> None:
        if ex.topk_ids.shape[0] != len(ex.input_ids) - ex.prompt_len:
            raise ValueError("one top-k row is required per completion token")
        self._buf.append(ex)
        if len(self._buf) >= self.shard_size:
            self._flush()

    def _flush(self) -> None:
        if not self._buf:
            return
        name = f"shard-{len(self.shards):05d}.safetensors"
        tok_off = np.cumsum([0] + [e.topk_ids.shape[0] for e in self._buf]).astype(np.int64)
        in_off = np.cumsum([0] + [len(e.input_ids) for e in self._buf]).astype(np.int64)
        save_file(
            {
                "topk_ids": np.concatenate([e.topk_ids for e in self._buf]).astype(np.int32),
                "topk_logprobs": np.concatenate([e.topk_logprobs for e in self._buf]).astype(np.float16),
                "input_ids": np.concatenate([e.input_ids for e in self._buf]).astype(np.int32),
                "token_offsets": tok_off,
                "input_offsets": in_off,
                "prompt_lens": np.array([e.prompt_len for e in self._buf], dtype=np.int32),
            },
            str(self.dir / name),
        )
        self.shards.append({"file": name, "first_example": self._n, "num_examples": len(self._buf)})
        self._n += len(self._buf)
        self._buf = []

    def close(self) -> dict:
        self._flush()
        manifest = {
            "format_version": FORMAT_VERSION,
            **self.meta,
            "num_examples": self._n,
            "shards": self.shards,
        }
        (self.dir / MANIFEST).write_text(json.dumps(manifest, indent=2))
        return manifest


class TeacherCache:
    """Random access to cached examples by their index in the training file."""

    def __init__(self, cache_dir: str | Path):
        self.dir = Path(cache_dir)
        self.manifest = json.loads((self.dir / MANIFEST).read_text())
        if self.manifest.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"unsupported cache format {self.manifest.get('format_version')}")
        self._loaded: dict[str, dict[str, np.ndarray]] = {}

    def __len__(self) -> int:
        return self.manifest["num_examples"]

    @property
    def top_k(self) -> int:
        return self.manifest["top_k"]

    @property
    def vocab_size(self) -> int:
        return self.manifest["vocab_size"]

    def _shard_for(self, idx: int) -> tuple[dict[str, np.ndarray], int]:
        for s in self.manifest["shards"]:
            if s["first_example"] <= idx < s["first_example"] + s["num_examples"]:
                if s["file"] not in self._loaded:
                    self._loaded = {s["file"]: load_file(str(self.dir / s["file"]))}  # keep one shard in RAM
                return self._loaded[s["file"]], idx - s["first_example"]
        raise IndexError(idx)

    def __getitem__(self, idx: int) -> CachedExample:
        d, j = self._shard_for(idx)
        t0, t1 = d["token_offsets"][j], d["token_offsets"][j + 1]
        i0, i1 = d["input_offsets"][j], d["input_offsets"][j + 1]
        return CachedExample(
            input_ids=d["input_ids"][i0:i1],
            prompt_len=int(d["prompt_lens"][j]),
            topk_ids=d["topk_ids"][t0:t1],
            topk_logprobs=d["topk_logprobs"][t0:t1],
        )
