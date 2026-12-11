"""Model backends. All take chat messages and return the reply text.

- OpenRouterBackend: any model on OpenRouter (OpenAI-compatible API).
  Needs OPENROUTER_API_KEY in the environment.
- HFLocalBackend: a Hugging Face model run locally (Colab T4 is fine for
  models up to ~4B in 4-bit). Use this for open models such as a small
  abstention-trained model, Qwen or Gemma.
- MockBackend: deterministic fake, used by the tests.
"""
from __future__ import annotations

import os
import random
import time


class Backend:
    name = "base"

    def chat(self, messages: list[dict], meta: dict | None = None) -> str:  # pragma: no cover
        raise NotImplementedError


class OpenRouterBackend(Backend):
    URL = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self, model: str, temperature: float = 0.0, max_tokens: int = 16,
                 api_key: str | None = None, retries: int = 4):
        self.model = model
        self.name = f"openrouter:{model}"
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not self.api_key:
            raise RuntimeError("Set OPENROUTER_API_KEY")
        self.retries = retries

    def chat(self, messages: list[dict], meta: dict | None = None) -> str:
        import requests

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        headers = {"Authorization": f"Bearer {self.api_key}",
                   "X-Title": "sinhala-abstain"}
        delay = 2.0
        for attempt in range(self.retries + 1):
            r = requests.post(self.URL, json=payload, headers=headers, timeout=120)
            if r.status_code == 200:
                data = r.json()
                return (data["choices"][0]["message"].get("content") or "").strip()
            if r.status_code in (429, 500, 502, 503) and attempt < self.retries:
                time.sleep(delay)
                delay *= 2
                continue
            raise RuntimeError(f"OpenRouter {r.status_code}: {r.text[:300]}")
        return ""


class HFLocalBackend(Backend):
    def __init__(self, model: str, max_new_tokens: int = 16, load_in_4bit: bool = True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = f"hf:{model}"
        self.tok = AutoTokenizer.from_pretrained(model)
        kwargs = {"device_map": "auto"}
        if load_in_4bit and torch.cuda.is_available():
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        else:
            kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model, **kwargs)
        self.max_new_tokens = max_new_tokens

    def chat(self, messages: list[dict], meta: dict | None = None) -> str:
        import torch

        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = self.tok(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class MockBackend(Backend):
    """Knows the answer with probability p_know (lower for Sinhala).

    When it does not know, it abstains with probability p_abstain if allowed,
    otherwise guesses. Used to test the pipeline end to end offline.
    """

    def __init__(self, answers: dict[str, str], p_know: dict[str, float],
                 p_abstain: float = 0.6, seed: int = 0):
        self.name = "mock"
        self.answers = answers
        self.p_know = p_know
        self.p_abstain = p_abstain
        self.seed = seed

    def chat(self, messages: list[dict], meta: dict | None = None) -> str:
        sid, lang = meta["sample_id"], meta["lang"]
        rng = random.Random(f"{self.seed}-{sid}-{lang}")
        knows = rng.random() < self.p_know.get(lang, 0.5)
        guess = rng.choice("ABCD")
        allowed_idk = "E." in messages[-1]["content"]
        if knows:
            return self.answers[sid]
        if allowed_idk and rng.random() < self.p_abstain:
            return "E"
        return guess


def make_backend(spec: str, **kw) -> Backend:
    """spec like 'openrouter:qwen/qwen3-8b' or 'hf:Qwen/Qwen3-4B'."""
    kind, _, model = spec.partition(":")
    if kind == "openrouter":
        return OpenRouterBackend(model, **kw)
    if kind == "hf":
        return HFLocalBackend(model, **kw)
    raise ValueError(f"Unknown backend spec {spec!r}")
