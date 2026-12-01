from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

from ..llm import ChatModel
from ..retrieval.base import RetrievedChunk

DEFAULT_MAX_TOKENS = 800
DEFAULT_MAX_CONTEXT_CHARS = 6000
ABSENCE_MARKER = "(no matching passage)"
MIN_QUOTE_CHARS = 12
MIN_QUOTE_WORDS = 3

PROMPT = f"""You verify an answer against retrieved context.

Split the answer into atomic factual statements. For each statement decide
whether the context supports it:
- if the statement is supported, set "supported": true and copy a quote from the
  context into "quote". The quote must be copied verbatim, at least three words
  long, and must appear in the context character for character;
- if it is not supported, set "supported": false and leave "quote" empty.

Do not judge whether the claim itself is true in the world; only whether the
context supports the statement. Do not merge statements. Return at least one.

If the answer states that the context does not cover something (for example
"not enough information") and that is true, mark the statement supported and
use "{ABSENCE_MARKER}" as the quote.

Return a single JSON object:
{{"statements": [{{"text": "...", "quote": "...", "supported": true}}]}}
Do not add any text outside the JSON object."""

PROMPT_HASH = hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()[:12]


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
    share: float | None
    cost_rub: float
    invalid_quotes: int = 0
    absence_claims: int = 0


class ChecklistJudge:
    """Sentence-level faithfulness with quotes verified against the context."""

    def __init__(
        self,
        model: str,
        client: ChatModel,
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
        temperature: float = 0.0,
        verify_quotes: bool = True,
    ) -> None:
        self.model = model
        self._client = client
        self._max_tokens = max_tokens
        self._max_context_chars = max_context_chars
        self._temperature = temperature
        self._verify_quotes = verify_quotes

    def judge(
        self, question: str, answer: str, contexts: Sequence[RetrievedChunk]
    ) -> ChecklistJudgment:
        messages = [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": _case(question, answer, contexts, self._max_context_chars)},
        ]
        completion = self._client.complete(
            messages,
            model=self.model,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            json_mode=True,
        )
        if not completion.text.strip():
            completion = self._client.complete(
                messages,
                model=self.model,
                temperature=self._temperature,
                max_tokens=min(self._max_tokens * 2, 8000),
                json_mode=True,
            )
        statements = _parse(completion.text, completion.model)
        invalid = absence = 0
        if self._verify_quotes:
            statements, invalid, absence = _verify(statements, contexts)
        factual = sum(1 for item in statements if not _is_absence(item))
        supported = sum(1 for item in statements if item.supported and not _is_absence(item))
        share = supported / factual if factual else None
        return ChecklistJudgment(
            statements=tuple(statements),
            share=share,
            cost_rub=completion.cost_rub,
            invalid_quotes=invalid,
            absence_claims=absence,
        )


def _is_absence(item: ChecklistStatement) -> bool:
    return _normalize(item.quote.strip().strip('"').strip("'")) == _normalize(ABSENCE_MARKER)


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _verify(
    statements: list[ChecklistStatement], contexts: Sequence[RetrievedChunk]
) -> tuple[list[ChecklistStatement], int, int]:
    haystack = _normalize(" ".join(f"{hit.chunk.title} {hit.chunk.text}" for hit in contexts))
    checked: list[ChecklistStatement] = []
    invalid = 0
    absence = 0
    for item in statements:
        if not item.supported:
            checked.append(item)
            continue
        quote = _normalize(item.quote.strip().strip('"').strip("'"))
        if quote == _normalize(ABSENCE_MARKER):
            absence += 1
            checked.append(item)
            continue
        if (
            len(quote) >= MIN_QUOTE_CHARS or len(quote.split()) >= MIN_QUOTE_WORDS
        ) and quote in haystack:
            checked.append(item)
            continue
        invalid += 1
        checked.append(ChecklistStatement(text=item.text, quote=item.quote, supported=False))
    return checked, invalid, absence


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
        raise ChecklistError(f"{model}: invalid JSON in checklist: {raw[:200]!r}") from error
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
        if supported is None and _normalize(str(quote).strip()) == _normalize(ABSENCE_MARKER):
            supported = True
        if not isinstance(supported, bool):
            raise ChecklistError(f"supported must be a boolean: {item!r}")
        statements.append(
            ChecklistStatement(text=text.strip(), quote=str(quote).strip(), supported=supported)
        )
    return statements
