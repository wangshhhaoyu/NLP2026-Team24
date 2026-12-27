"""API-backed chat model (Anthropic-compatible Messages endpoint).

The sandbox cannot reach ``api.openai.com`` and cannot host a multi-billion
parameter model locally (6 GB VRAM), but the environment provides an
Anthropic-compatible endpoint.  We use it to add a *frontier-scale* model to
the comparison ladder:

    GPT-2 124M  ->  Qwen2-1.5B  ->  <API model>

Unlike the local models, the API exposes no token log-probabilities, so the
likelihood-based multiple-choice protocol is not available for this tier; it
is evaluated with the open-ended generation protocol only.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

DEFAULT_MODEL = os.environ.get("HALLU_API_MODEL", "MiniMax-M2.7")
MAX_WORKERS = int(os.environ.get("HALLU_API_WORKERS", "8"))
MAX_RETRIES = 8


class APIChatModel:
    """Minimal client for an Anthropic-compatible ``/v1/messages`` endpoint."""

    def __init__(self, model: str = DEFAULT_MODEL, base_url: str | None = None,
                 token: str | None = None, max_tokens: int = 320, temperature: float = 0.0):
        self.model = model
        self.base_url = (base_url or os.environ.get("ANTHROPIC_BASE_URL", "")).rstrip("/")
        self.token = token or os.environ.get("ANTHROPIC_AUTH_TOKEN", "")
        self.max_tokens = max_tokens
        self.temperature = temperature
        if not self.base_url or not self.token:
            raise RuntimeError(
                "ANTHROPIC_BASE_URL / ANTHROPIC_AUTH_TOKEN are not set; "
                "the API tier cannot be run in this environment."
            )

    # ------------------------------------------------------------------ #
    def _one(self, prompt: str, temperature: float | None = None) -> str:
        body = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature if temperature is None else temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        req = urllib.request.Request(
            self.base_url + "/v1/messages",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "content-type": "application/json",
                "x-api-key": self.token,
                "anthropic-version": "2023-06-01",
            },
        )
        last = None
        empty_streak = 0
        for attempt in range(MAX_RETRIES):
            try:
                with urllib.request.urlopen(req, timeout=180) as resp:
                    data = json.load(resp)
                text = "".join(
                    b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"
                )
                if text.strip():
                    return text
                # Some completions come back with only a reasoning block (the
                # answer was cut off by the token budget).  Retry a few times
                # with a larger budget before giving up on this prompt.
                empty_streak += 1
                if empty_streak >= 3:
                    return ""
                self.max_tokens = min(self.max_tokens * 2, 4096)
                body["max_tokens"] = self.max_tokens
                time.sleep(2)
                continue
            except urllib.error.HTTPError as exc:
                last = exc
                # 429 = rate limited: the shared account also serves other
                # traffic, so back off for a while instead of hammering it.
                if exc.code == 429:
                    wait = min(60 * (attempt + 1), 180)
                else:
                    wait = min(2 ** attempt, 30)
                time.sleep(wait)
            except Exception as exc:  # network error -> retry with backoff
                last = exc
                time.sleep(min(2 ** attempt, 30))
        raise RuntimeError(f"API call failed after {MAX_RETRIES} attempts: {last}")

    # ------------------------------------------------------------------ #
    def complete(self, prompts: list[str], temperature: float | None = None,
                 workers: int = MAX_WORKERS) -> list[str]:
        """Complete a list of prompts concurrently, preserving the order.

        A prompt that keeps failing yields an empty string instead of aborting
        the whole run; empty answers are scored as hallucinations, which is
        the honest way to treat a model that refused to answer.
        """
        def safe(p: str) -> str:
            try:
                return self._one(p, temperature)
            except Exception as exc:
                print(f"  [api] giving up on a prompt: {exc}", flush=True)
                return ""

        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(safe, prompts))

    def complete_many(self, prompts: list[str], n: int, temperature: float,
                      workers: int = MAX_WORKERS) -> list[list[str]]:
        """Return ``n`` samples for each prompt."""
        jobs = [p for p in prompts for _ in range(n)]
        flat = self.complete(jobs, temperature=temperature, workers=workers)
        return [flat[i * n: (i + 1) * n] for i in range(len(prompts))]
