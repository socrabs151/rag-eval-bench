from __future__ import annotations

from collections.abc import Sequence

import pytest

from rag_eval_bench.chunking import Chunk
from rag_eval_bench.evaluation.judge import (
    CLAIM_RUBRIC_HASH,
    RUBRIC_HASH,
    JudgeError,
    LLMJudge,
)
from rag_eval_bench.llm import Completion
from rag_eval_bench.retrieval.base import RetrievedChunk


class RecordingClient:
    def __init__(self, text: str, cost_rub: float = 0.01) -> None:
        self._text = text
        self._cost = cost_rub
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
            prompt_tokens=100,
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


def test_judge_parses_scores_and_cost() -> None:
    client = RecordingClient(
        '{"faithfulness": 2, "relevance": 1, "reason": "partly relevant"}', cost_rub=0.004
    )

    judgment = LLMJudge("judge-model", client).judge("Question?", "Answer.", _hits())

    assert (judgment.faithfulness, judgment.relevance) == (2, 1)
    assert judgment.reason == "partly relevant"
    assert judgment.cost_rub == pytest.approx(0.004)
    assert client.calls[0]["json_mode"] is True
    assert client.calls[0]["model"] == "judge-model"


def test_judge_reads_json_inside_prose() -> None:
    client = RecordingClient('Sure.\n{"faithfulness": 0, "relevance": 2, "reason": "no"}')

    judgment = LLMJudge("m", client).judge("q", "a", _hits(1))

    assert judgment.faithfulness == 0
    assert judgment.relevance == 2


@pytest.mark.parametrize(
    "payload",
    [
        '{"faithfulness": 3, "relevance": 1, "reason": "x"}',
        '{"faithfulness": true, "relevance": 1, "reason": "x"}',
        '{"faithfulness": "2", "relevance": 1, "reason": "x"}',
        '{"relevance": 1, "reason": "x"}',
        "no json here",
    ],
)
def test_judge_rejects_invalid_output(payload: str) -> None:
    client = RecordingClient(payload)

    with pytest.raises(JudgeError):
        LLMJudge("m", client).judge("q", "a", _hits(1))


def test_judge_prompt_contains_question_answer_and_context() -> None:
    client = RecordingClient('{"faithfulness": 1, "relevance": 1, "reason": "ok"}')

    LLMJudge("m", client).judge("What is BM25?", "A ranking function.", _hits(2))

    messages: Sequence[dict[str, str]] = client.calls[0]["messages"]
    assert "faithfulness" in messages[0]["content"].lower()
    body = messages[1]["content"]
    assert "What is BM25?" in body
    assert "A ranking function." in body
    assert "Passage 1." in body


def test_judge_truncates_long_context() -> None:
    client = RecordingClient('{"faithfulness": 1, "relevance": 1, "reason": "ok"}')
    judge = LLMJudge("m", client, max_context_chars=40)

    judge.judge("q", "a", _hits(3))

    body = client.calls[0]["messages"][1]["content"]
    assert "Passage 0." in body
    assert "Passage 2." not in body


def test_claim_task_uses_the_verdict_rubric() -> None:
    client = RecordingClient('{"faithfulness": 2, "relevance": 2, "reason": "ok"}')

    LLMJudge("m", client, task="claim").judge("Claim.", "Verdict: supported.", _hits(1))

    system = client.calls[0]["messages"][0]["content"]
    assert "scientific claim" in system
    assert "verdict" in system.lower()


def test_rubric_fingerprints_differ_between_tasks() -> None:
    assert RUBRIC_HASH != CLAIM_RUBRIC_HASH
    assert len(RUBRIC_HASH) == len(CLAIM_RUBRIC_HASH) == 12
