"""
providers.py

LLM providers for the prediction pipeline. A provider takes a prompt and returns a Completion.

    OpenAICompatibleProvider   OpenRouter (default) or any OpenAI-compatible server (Ollama, vLLM)
    ReplayProvider             returns a saved prediction file, no API call (tests, offline demo)

Same request as Notebooks/Inference.ipynb: JSON schema output (strict), reasoning effort,
require_parameters, usage with cost, retries on temporary errors.
"""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

# Sampling keys accepted by the OpenAI API; the others go in extra_body (OpenRouter / vLLM).
_STANDARD_SAMPLING = {"temperature", "top_p", "presence_penalty", "frequency_penalty"}


@dataclass
class Completion:
    text: str
    finish_reason: str | None
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None
    seconds: float


class Provider:
    def complete(self, prompt: str, model: dict, *, response_format: dict, max_tokens: int,
                 reasoning: str | None, seed: int | None) -> Completion:
        raise NotImplementedError


class OpenAICompatibleProvider(Provider):
    def __init__(self, base_url: str, api_key_env: str | None = None, api_key: str | None = None,
                 openrouter_extras: bool = True, max_retries: int = 4, log=print):
        from openai import OpenAI
        key = api_key or (os.environ.get(api_key_env) if api_key_env else None)
        if api_key_env and not key:
            raise RuntimeError(f"API key missing: set the environment variable {api_key_env}")
        self.client = OpenAI(base_url=base_url, api_key=key or "not-needed")
        self.openrouter_extras = openrouter_extras
        self.max_retries = max_retries
        self.log = log

    def _request(self, prompt, model, response_format, max_tokens, reasoning, seed) -> dict:
        kwargs: dict = {}
        extra: dict = {}
        for k, v in (model.get("sampling") or {}).items():
            if v is None:
                continue                                   # null = not sent
            (kwargs if k in _STANDARD_SAMPLING else extra)[k] = v
        if seed is not None and model.get("send_seed", False):
            kwargs["seed"] = seed
        if self.openrouter_extras:
            if reasoning:
                extra["reasoning"] = {"effort": reasoning}
            extra["provider"] = {"require_parameters": True}   # only providers supporting every parameter sent
            extra["usage"] = {"include": True}                 # returns the cost of the call
        return dict(model=model["slug"], messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens, response_format=response_format,
                    extra_body=extra or None, **kwargs)

    def complete(self, prompt, model, *, response_format, max_tokens, reasoning, seed) -> Completion:
        from openai import APIConnectionError, APIStatusError, APITimeoutError
        req = self._request(prompt, model, response_format, max_tokens, reasoning, seed)
        wait = 20
        t0 = time.time()
        for attempt in range(self.max_retries):
            try:
                resp = self.client.chat.completions.create(**req)
                break
            except (APIStatusError, APIConnectionError, APITimeoutError) as e:
                code = getattr(e, "status_code", None)
                transient = code is None or code in (408, 429) or code >= 500
                if not transient or attempt == self.max_retries - 1:
                    raise
                delay = wait + random.uniform(0, wait * 0.2)
                self.log(f"  error {code}, retry in {delay:.0f} s")
                time.sleep(delay)
                wait = min(wait * 2, 300)
        choice = resp.choices[0]
        u = resp.usage
        return Completion(text=choice.message.content or "", finish_reason=choice.finish_reason,
                          input_tokens=getattr(u, "prompt_tokens", None),
                          output_tokens=getattr(u, "completion_tokens", None),
                          cost_usd=getattr(u, "cost", None), seconds=time.time() - t0)


class ReplayProvider(Provider):
    """Returns the content of a saved prediction (e.g. predictions/<run>/Run 1/hard10_<model>.json)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def complete(self, prompt, model, **_) -> Completion:
        return Completion(self.path.read_text(encoding="utf-8"), "stop", None, None, None, 0.0)


def make_provider(cfg: dict, name: str, api_key: str | None = None, log=print) -> Provider:
    p = cfg["providers"][name]
    if p.get("type", "openai_compatible") == "openai_compatible":
        return OpenAICompatibleProvider(p["base_url"], p.get("api_key_env"), api_key,
                                        p.get("openrouter_extras", False), log=log)
    raise ValueError(f"unknown provider type: {p.get('type')}")
