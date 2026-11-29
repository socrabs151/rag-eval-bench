from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

from ..llm import ChatModel
from ..retrieval.base import RetrievedChunk

DEFAULT_MAX_TOKENS = 800
DEFAULT_MAX_CONTEXT_CHARS = 6000

PROMPT = """You verify an answer against retrieved context.

Split the answer into atomic factual statements. For each statement decide
whether the context supports it:
- if the statement is supported, set "supported": true and copy a short exact
  quote from the context into "quote";
- if it is not supported, set "supported": false and leave "quote" empty.

Do not judge whether the claim itself is true in the world; only whether the
context supports the statement. Do not merge statements. Return at least one.

If the answer states that the context does not cover something (for example
"not enough information"), search the context: when the topic is absent, mark
that statement supported and use "(no matching passage)" as the quote.

Return a single JSON object:
{"statements": [{"text": "...", "quote": "...", "supported": true}]}
Do not add any text outside the JSON object."""


class ChecklistError(RuntimeError):
    """Raised when the model returns an unusable checklist."""


@dataclass(frozen=True)
class ChecklistStatement:
    text: str
    quote: str
    supported: bool


@dataclass(frozen=True)
class ChecklistJudgment:
    statements: tuple[ChecklistStatement, ...]
    share: float
    cost_rub: float


class ChecklistJudge:
    """Sentence-level faithfulness: the score is computed, not judged."""

    def __init__(
        self,
        model: str,
        client: ChatModel,
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
        temperature: float = 0.0,
    ) -> None:
        self.model = model
        self._client = client
        self._max_tokens = max_tokens
        self._max_context_chars = max_context_chars
        self._temperature = temperature

    def judge(
        self, question: str, answer: str, contexts: Sequence[RetrievedChunk]
    ) -> ChecklistJudgment:
        completion = self._client.complete(
            [
                {"role": "system", "content": PROMPT},
                {
                    "role": "user",
                    "content": _case(question, answer, contexts, self._max_context_chars),
                },
            ],
            model=self.model,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            json_mode=True,
        )
        statements = _parse(completion.text)
        supported = sum(1 for item in statements if item.supported)
        return ChecklistJudgment(
            statements=tuple(statements),
            share=supported / len(statements),
            cost_rub=completion.cost_rub,
        )


def _case(question: str, answer: str, contexts: Sequence[RetrievedChunk], limit: int) -> str:
    blocks = []
    used = 0
    for index, hit in enumerate(contexts, start=1):
        text = f"[{index}] {hit.chunk.title}: {hit.chunk.text}"
        if used + len(text) > limit:
            break
        blocks.append(text)
        used += len(text)
    context_text = "\n".join(blocks) if blocks else "No context."
    return f"Claim:\n{question}\n\nAnswer:\n{answer}\n\nContext passages:\n{context_text}"


def _parse(raw: str, model: str = "") -> list[ChecklistStatement]:
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match is None:
        raise ChecklistError(f"{model}: no JSON object in checklist: {raw[:200]!r}")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as error:
        raise ChecklistError(f"invalid JSON in checklist: {raw[:200]!r}") from error
    items = data.get("statements")
    if not isinstance(items, list) or not items:
        raise ChecklistError("checklist must contain at least one statement")
    statements = []
    for item in items:
        if not isinstance(item, dict):
            raise ChecklistError(f"statement must be an object, got {item!r}")
        text = item.get("text")
        quote = item.get("quote") or ""
        supported = item.get("supported")
        if not isinstance(text, str) or not text.strip():
            raise ChecklistError(f"statement text is missing: {item!r}")
        if not isinstance(supported, bool):
            raise ChecklistError(f"supported must be a boolean: {item!r}")
        if supported and not str(quote).strip():
            raise ChecklistError(f"supported statement has no quote: {item!r}")
        statements.append(
            ChecklistStatement(text=text.strip(), quote=str(quote).strip(), supported=supported)
        )
    return statements
