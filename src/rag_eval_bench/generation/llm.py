from __future__ import annotations

import time
from collections.abc import Sequence

from ..llm import ChatModel
from ..retrieval.base import RetrievedChunk
from .base import Generation, build_claim_prompt, build_prompt

DEFAULT_MAX_TOKENS = 220
DEFAULT_MAX_PROMPT_CHARS = 12000


class LLMGenerator:
    """Grounded generator backed by a hosted chat model."""

    name = "llm"

    def __init__(
        self,
        model: str,
        client: ChatModel,
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        max_prompt_chars: int = DEFAULT_MAX_PROMPT_CHARS,
        task: str = "qa",
    ) -> None:
        if task not in ("qa", "claim"):
            raise ValueError(f"unknown task: {task}")
        self.task = task
        self.model = model
        self._client = client
        self._max_tokens = max_tokens
        self._max_prompt_chars = max_prompt_chars
        self._build_prompt = build_claim_prompt if task == "claim" else build_prompt

    def generate(self, question: str, contexts: Sequence[RetrievedChunk]) -> Generation:
        kept = list(contexts)
        prompt = self._build_prompt(question, kept)
        while len(prompt) > self._max_prompt_chars and len(kept) > 1:
            kept.pop()
            prompt = self._build_prompt(question, kept)

        started = time.perf_counter()
        completion = self._client.complete(
            [{"role": "user", "content": prompt}],
            model=self.model,
            max_tokens=self._max_tokens,
            temperature=0.0,
        )
        elapsed = int((time.perf_counter() - started) * 1000)
        return Generation(
            text=completion.text.strip(),
            latency_ms=elapsed,
            tokens=completion.prompt_tokens + completion.completion_tokens,
            cost_rub=completion.cost_rub,
        )
