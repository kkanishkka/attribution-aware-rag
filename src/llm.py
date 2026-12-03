"""Pluggable LLM provider (Groq or Gemini) with a disk cache, retries, timeout and rate limiting.

Every call is cached under data/cache/llm/<sha256>.json, keyed by (provider, model, prompt, params),
so re-running any script is free and the demo works offline.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import sys
import time
from dataclasses import dataclass

import config


class LLMUnavailable(RuntimeError):
    """Raised when a call is not in the cache and no live provider can be used."""


@dataclass
class LLMResponse:
    text: str
    mean_logprob: float | None = None  # mean token log-probability, if the provider exposes it
    cached: bool = False


def _provider() -> tuple[str, str]:
    """(provider, model). Groq is preferred; with no keys we still use the cached provider's namespace."""
    if config.LLM_PROVIDER in ("groq", "gemini"):
        return config.LLM_PROVIDER, config.GROQ_MODEL if config.LLM_PROVIDER == "groq" else config.GEMINI_MODEL
    if config.GROQ_API_KEY or not config.GEMINI_API_KEY:
        return "groq", config.GROQ_MODEL
    return "gemini", config.GEMINI_MODEL


class LLM:
    """Thin client: cache lookup -> rate-limited live call with exponential backoff -> cache write."""

    def __init__(self, offline: bool = False):
        self.provider, self.model = _provider()
        self.offline = offline
        self._last_call = 0.0
        self._client = None
        self.logprobs_supported = self.provider == "groq"  # probed lazily; disabled on first refusal
        self.stats = {"hits": 0, "calls": 0}

    # ------------------------------------------------------------ cache
    def _key(self, prompt: str, system: str, temperature: float, max_tokens: int, sample: int) -> str:
        blob = json.dumps([self.provider, self.model, system, prompt, temperature, max_tokens, sample])
        return hashlib.sha256(blob.encode()).hexdigest()

    def has_live_access(self) -> bool:
        return not self.offline and bool(config.GROQ_API_KEY if self.provider == "groq" else config.GEMINI_API_KEY)

    def complete(self, prompt: str, system: str = "", temperature: float = config.LLM_TEMPERATURE,
                 max_tokens: int = config.LLM_MAX_TOKENS, sample: int = 0) -> LLMResponse:
        """Return the completion for `prompt`, from cache when possible."""
        key = self._key(prompt, system, temperature, max_tokens, sample)
        path = config.LLM_CACHE_DIR / f"{key}.json"
        if path.exists():
            d = json.loads(path.read_text())
            self.stats["hits"] += 1
            return LLMResponse(d["text"], d.get("mean_logprob"), cached=True)
        if not self.has_live_access():
            raise LLMUnavailable("This question is not in the offline cache and no API key is available.")
        text, mlp = self._call_with_retries(prompt, system, temperature, max_tokens)
        path.write_text(json.dumps({"provider": self.provider, "model": self.model, "prompt": prompt,
                                    "temperature": temperature, "sample": sample, "text": text,
                                    "mean_logprob": mlp}))
        self.stats["calls"] += 1
        return LLMResponse(text, mlp)

    # ------------------------------------------------------------ live calls
    def _throttle(self) -> None:
        wait = config.LLM_SLEEP_SECONDS - (time.time() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.time()

    def _call_with_retries(self, prompt, system, temperature, max_tokens) -> tuple[str, float | None]:
        delay = 2.0
        for attempt in range(config.LLM_MAX_RETRIES):
            self._throttle()
            try:
                if self.provider == "groq":
                    return self._groq(prompt, system, temperature, max_tokens)
                return self._gemini(prompt, system, temperature, max_tokens)
            except Exception as e:  # noqa: BLE001 - classify and retry transient errors
                msg = str(e).lower()
                if self.provider == "groq" and self.logprobs_supported and "logprob" in msg:
                    self.logprobs_supported = False  # provider refused logprobs: retry without
                    continue
                transient = any(s in msg for s in ("rate", "429", "timeout", "timed out", "503", "502", "500",
                                                   "overloaded", "unavailable", "connection", "resource_exhausted"))
                if "perday" in msg:
                    raise LLMUnavailable("Daily free-tier quota reached for this model; rerun after it resets.") from e
                if not transient or attempt == config.LLM_MAX_RETRIES - 1:
                    raise
                wait = _retry_after(e) or delay + random.random()
                print(f"  [llm] {type(e).__name__}: {str(e)[:100]!r} -> retry in {wait:.0f}s", file=sys.stderr)
                time.sleep(wait)
                delay = min(delay * 2, 60)
        raise RuntimeError("unreachable")

    def _groq(self, prompt, system, temperature, max_tokens):
        if self._client is None:
            from groq import Groq
            self._client = Groq(api_key=config.GROQ_API_KEY, timeout=config.LLM_TIMEOUT_S, max_retries=0)
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        kwargs = {"logprobs": True} if self.logprobs_supported else {}
        if "gpt-oss" in self.model:
            kwargs.update(reasoning_effort="low", include_reasoning=False)  # keep hidden reasoning short
            max_tokens += 600
        r = self._client.chat.completions.create(model=self.model, messages=msgs, temperature=temperature,
                                                 max_tokens=max_tokens, **kwargs)
        choice = r.choices[0]
        mlp = None
        lp = getattr(choice, "logprobs", None)
        if lp is not None and getattr(lp, "content", None):
            vals = [t.logprob for t in lp.content if t.logprob is not None]
            mlp = sum(vals) / len(vals) if vals else None
        elif self.logprobs_supported:
            self.logprobs_supported = False  # accepted the flag but returned nothing
        return (choice.message.content or "").strip(), mlp

    def _gemini(self, prompt, system, temperature, max_tokens):
        from google import genai
        from google.genai import types
        if self._client is None:
            self._client = genai.Client(api_key=config.GEMINI_API_KEY,
                                        http_options=types.HttpOptions(timeout=config.LLM_TIMEOUT_S * 1000))
        extra = {"thinking_config": types.ThinkingConfig(thinking_budget=0)} if "2.5" in self.model else {}
        cfg = types.GenerateContentConfig(temperature=temperature, max_output_tokens=max_tokens,
                                          system_instruction=system or None, **extra)
        r = self._client.models.generate_content(model=self.model, contents=prompt, config=cfg)
        return (r.text or "").strip(), None


def _retry_after(e: Exception) -> float | None:
    """Seconds to wait as suggested by the provider's 429 response, if any."""
    m = re.search(r"retry in ([\d.]+)s|retryDelay': '(\d+)s", str(e))  # Gemini puts it in the body
    if m:
        return min(float(m.group(1) or m.group(2)) + 1.0, 120)
    resp = getattr(e, "response", None)
    try:
        v = resp.headers.get("retry-after") if resp is not None else None
        return min(float(v) + 0.5, 120) if v else None
    except (TypeError, ValueError):
        return None


def mean_prob(mean_logprob: float | None) -> float | None:
    return None if mean_logprob is None else float(math.exp(mean_logprob))


_SHARED: dict[bool, LLM] = {}


def get_llm(offline: bool = False) -> LLM:
    """Process-wide client (keeps the rate limiter state shared)."""
    if offline not in _SHARED:
        _SHARED[offline] = LLM(offline=offline)
    return _SHARED[offline]
