from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

from ..llm import ChatModel
from ..retrieval.base import RetrievedChunk

DEFAULT_MAX_TOKENS = 600
DEFAULT_MAX_CONTEXT_CHARS = 6000
MAX_SCORE = 2

CLAIM_RUBRIC = """You evaluate verdicts produced by a retrieval-augmented system.

The input is a scientific claim. The answer should decide whether the claim is
supported, refuted, or there is not enough information, and explain why.

Faithfulness: whether the explanation is supported by the context passages.
2 = every statement is supported, 1 = partly supported or one detail is
unsupported, 0 = unsupported or contradicts the context.
Relevance: whether the answer gives a clear verdict for the claim.
2 = clear verdict with reasoning, 1 = vague or only partially addresses the
claim, 0 = no verdict.

Return a single JSON object:
{"faithfulness": 0|1|2, "relevance": 0|1|2, "reason": "at most 200 characters"}
Do not add any text outside the JSON object."""

RUBRIC = """You evaluate answers produced by a retrieval-augmented system.

Faithfulness: whether every factual statement in the answer is supported by the
context passages. 2 = fully supported, 1 = partly supported or one detail is
unsupported, 0 = unsupported or contradicts the context.
Relevance: whether the answer addresses the question. 2 = directly answers it,
1 = partially or misses part of it, 0 = off-topic.

Return a single JSON object:
{"faithfulness": 0|1|2, "relevance": 0|1|2, "reason": "at most 200 characters"}
Do not add any text outside the JSON object."""


def _fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


RUBRIC_HASH = _fingerprint(RUBRIC)
CLAIM_RUBRIC_HASH = _fingerprint(CLAIM_RUBRIC)


class JudgeError(RuntimeError):
    """Raised when the model returns an unusable judgement."""


@dataclass(frozen=True)
class Judgment:
    faithfulness: int
    relevance: int
    reason: str
    cost_rub: float


class LLMJudge:
    """LLM-as-a-judge with a fixed rubric and validated structured output."""

    def __init__(
        self,
        model: str,
        client: ChatModel,
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
        task: str = "qa",
    ) -> None:
        if task not in ("qa", "claim"):
            raise ValueError(f"unknown task: {task}")
        self.task = task
        self._rubric = CLAIM_RUBRIC if task == "claim" else RUBRIC
        self.model = model
        self._client = client
        self._max_tokens = max_tokens
        self._max_context_chars = max_context_chars

    def judge(self, question: str, answer: str, contexts: Sequence[RetrievedChunk]) -> Judgment:
        completion = self._client.complete(
            [
                {"role": "system", "content": self._rubric},
                {
                    "role": "user",
                    "content": _build_case(question, answer, contexts, self._max_context_chars),
                },
            ],
            model=self.model,
            temperature=0.0,
            max_tokens=self._max_tokens,
            json_mode=True,
        )
        return _parse(completion.text, completion.cost_rub)


def _build_case(question: str, answer: str, contexts: Sequence[RetrievedChunk], limit: int) -> str:
    blocks = []
    used = 0
    for index, hit in enumerate(contexts, start=1):
        text = f"[{index}] {hit.chunk.title}: {hit.chunk.text}"
        if used + len(text) > limit:
            break
        blocks.append(text)
        used += len(text)
    context_text = "\n".join(blocks) if blocks else "No context."
    return f"Question:\n{question}\n\nAnswer:\n{answer}\n\nContext passages:\n{context_text}"


def _parse(raw: str, cost_rub: float) -> Judgment:
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match is None:
        raise JudgeError(f"no JSON object in judgement: {raw[:200]!r}")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as error:
        raise JudgeError(f"invalid JSON in judgement: {raw[:200]!r}") from error
    return Judgment(
        faithfulness=_score(data, "faithfulness"),
        relevance=_score(data, "relevance"),
        reason=str(data.get("reason", ""))[:200],
        cost_rub=cost_rub,
    )


def _score(data: dict, key: str) -> int:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX_SCORE:
        raise JudgeError(f"{key} must be an integer from 0 to {MAX_SCORE}, got {value!r}")
    return value
