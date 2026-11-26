from __future__ import annotations

from collections.abc import Sequence

import pytest

from rag_eval_bench.chunking import Chunk
from rag_eval_bench.generation.llm import LLMGenerator
from rag_eval_bench.llm import Completion
from rag_eval_bench.retrieval.base import RetrievedChunk


class RecordingClient:
    def __init__(self, text: str, cost_rub: float = 0.01, prompt_tokens: int = 100) -> None:
        self._text = text
        self._cost = cost_rub
        self._prompt_tokens = prompt_tokens
        self.calls: list[dict] = []

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 300,
        json_mode: bool = False,
    ) -> Completion:
        self.calls.append(
            {
                "messages": messages,
                "model": model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "json_mode": json_mode,
            }
        )
        return Completion(
            text=self._text,
            model=model,
            prompt_tokens=self._prompt_tokens,
            completion_tokens=20,
            cost_rub=self._cost,
        )


def _hits(n: int = 2) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk=Chunk(id=f"d{i}#0", doc_id=f"d{i}", title=f"Title {i}", text=f"Passage {i}."),
            score=1.0,
        )
        for i in range(n)
    ]


def test_generator_uses_grounded_prompt_and_reports_cost() -> None:
    client = RecordingClient("An answer [1].", cost_rub=0.0023)

    generation = LLMGenerator("openai/gpt-4o-mini", client).generate("Why?", _hits())

    assert generation.text == "An answer [1]."
    assert generation.cost_rub == pytest.approx(0.0023)
    assert generation.tokens == 120
    call = client.calls[0]
    prompt = call["messages"][0]["content"]
    assert "Answer the question using only the context" in prompt
    assert "Passage 0." in prompt
    assert call["temperature"] == 0.0
    assert call["json_mode"] is False


def test_generator_drops_contexts_that_do_not_fit() -> None:
    client = RecordingClient("ok")
    hits = _hits(5)
    generator = LLMGenerator("m", client, max_prompt_chars=260)

    generator.generate("Why?", hits)

    prompt = client.calls[0]["messages"][0]["content"]
    assert "Passage 4." not in prompt


def test_generator_keeps_at_least_one_context() -> None:
    client = RecordingClient("ok")
    generator = LLMGenerator("m", client, max_prompt_chars=10)

    generator.generate("Why?", _hits(3))

    prompt = client.calls[0]["messages"][0]["content"]
    assert "Passage 0." in prompt
    assert "Passage 1." not in prompt


def test_generation_protocol_is_sequence_friendly() -> None:
    client = RecordingClient("ok")
    hits: Sequence[RetrievedChunk] = tuple(_hits(2))

    generation = LLMGenerator("m", client).generate("q", hits)

    assert generation.text == "ok"


def test_claim_task_uses_the_verdict_prompt() -> None:
    client = RecordingClient("Verdict: supported [1].")

    LLMGenerator("m", client, task="claim").generate("Vitamin B12 lowers homocysteine.", _hits(2))

    prompt = client.calls[0]["messages"][0]["content"]
    assert "scientific claim" in prompt
    assert "supported, refuted" in prompt


def test_unknown_task_is_rejected() -> None:
    with pytest.raises(ValueError, match="task"):
        LLMGenerator("m", RecordingClient("x"), task="chat")
