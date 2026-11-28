"""Where judge prompts get sent. A backend turns a list of chat messages into a string.

- ``OpenAICompatibleBackend``: any server speaking the OpenAI chat-completions API.
  That covers Ollama (``http://localhost:11434/v1``), vLLM, llama.cpp server, and hosted APIs.
- ``HFBackend``: a local Hugging Face model (e.g. on a Colab T4). Needs the ``[hf]`` extra.
- ``ScriptedBackend``: returns canned answers, for tests and dry runs.
"""
from __future__ import annotations

import os
import time
from typing import Callable, Protocol, Sequence

import httpx

__all__ = ["Backend", "Message", "OpenAICompatibleBackend", "HFBackend", "ScriptedBackend"]

Message = dict  # {"role": "system" | "user" | "assistant", "content": str}


class Backend(Protocol):
    name: str

    def complete(self, messages: Sequence[Message], *, temperature: float = 0.0, max_tokens: int = 512) -> str: ...


class OpenAICompatibleBackend:
    def __init__(self, model: str, base_url: str = "http://localhost:11434/v1",
                 api_key_env: str = "OPENAI_API_KEY", timeout_s: float = 120.0, retries: int = 3):
        self.model = model
        self.name = f"openai-compatible:{model}"
        self.base_url = base_url.rstrip("/")
        self.api_key = os.environ.get(api_key_env, "not-needed")
        self.retries = retries
        self.client = httpx.Client(timeout=timeout_s)

    def complete(self, messages, *, temperature=0.0, max_tokens=512) -> str:
        payload = {"model": self.model, "messages": list(messages), "temperature": temperature,
                   "max_tokens": max_tokens}
        last: Exception | None = None
        for attempt in range(self.retries):
            try:
                r = self.client.post(f"{self.base_url}/chat/completions", json=payload,
                                     headers={"Authorization": f"Bearer {self.api_key}"})
                if r.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError("retryable", request=r.request, response=r)
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"] or ""
            except (httpx.TransportError, httpx.HTTPStatusError) as e:
                last = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"judge backend failed after {self.retries} attempts: {last}")


class HFBackend:
    """Run the judge with transformers. Loaded lazily so the base install stays light."""

    def __init__(self, model: str, device_map: str = "auto", load_in_4bit: bool = False, dtype: str = "float16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        kwargs: dict = {"device_map": device_map, "dtype": getattr(torch, dtype)}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=getattr(torch, dtype), bnb_4bit_quant_type="nf4")
        self.name = f"hf:{model}"
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model, **kwargs)
        self.model.eval()

    def complete(self, messages, *, temperature=0.0, max_tokens=512) -> str:
        import torch

        ids = self.tokenizer.apply_chat_template(list(messages), add_generation_prompt=True,
                                                 return_tensors="pt").to(self.model.device)
        gen = {"max_new_tokens": max_tokens, "pad_token_id": self.tokenizer.eos_token_id}
        gen.update({"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False})
        with torch.no_grad():
            out = self.model.generate(ids, **gen)
        return self.tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


class ScriptedBackend:
    """Returns ``responder(messages)``, or cycles through a list of fixed strings."""

    def __init__(self, responses: Sequence[str] | Callable[[Sequence[Message]], str], name: str = "scripted"):
        self.name = name
        self._responses = responses
        self._i = 0
        self.calls: list[list[Message]] = []

    def complete(self, messages, *, temperature=0.0, max_tokens=512) -> str:
        self.calls.append(list(messages))
        if callable(self._responses):
            return self._responses(messages)
        out = self._responses[self._i % len(self._responses)]
        self._i += 1
        return out
