from __future__ import annotations

import hashlib
import json

import pytest

from rag_eval_bench.chunking import Chunk
from rag_eval_bench.evaluation.judge_checklist import (
    PROMPT,
    PROMPT_HASH,
    ChecklistError,
    ChecklistJudge,
    _parse,
)
from rag_eval_bench.evaluation.runner import run_experiment
from rag_eval_bench.llm import Completion
from rag_eval_bench.retrieval.base import RetrievedChunk
from rag_eval_bench.storage import Store


class FakeClient:
    def __init__(self, payload: str, cost_rub: float = 0.01) -> None:
        self._payload = payload
        self._cost = cost_rub
        self.calls = 0

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 300,
        json_mode: bool = False,
    ) -> Completion:
        self.calls += 1
        return Completion(self._payload, model, 100, 50, self._cost)


def _hits() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk=Chunk(
                id="a#0", doc_id="a", title="T", text="Passage with enough words to verify."
            ),
            score=1.0,
        )
    ]


def test_checklist_share_is_computed_from_statements() -> None:
    payload = json.dumps(
        {
            "statements": [
                {"text": "one", "quote": "Passage with enough words to verify.", "supported": True},
                {"text": "two", "quote": "", "supported": False},
            ]
        }
    )
    judge = ChecklistJudge("m", FakeClient(payload))

    judgment = judge.judge("q", "answer", _hits())

    assert judgment.share == pytest.approx(0.5)
    assert len(judgment.statements) == 2
    assert judgment.statements[0].supported is True


@pytest.mark.parametrize(
    "payload",
    [
        "no json",
        json.dumps({"statements": []}),
        json.dumps({"statements": [{"text": "", "quote": "", "supported": True}]}),
        json.dumps({"statements": [{"text": "one", "quote": "q", "supported": "yes"}]}),
    ],
)
def test_checklist_rejects_invalid_output(payload: str) -> None:
    with pytest.raises(ChecklistError):
        _parse(payload)


def test_runner_records_checklist_mode(tmp_path: object) -> None:
    import pathlib

    payload = json.dumps(
        {"statements": [{"text": "one", "quote": "(no matching passage)", "supported": True}]}
    )
    root = pathlib.Path(__file__).resolve().parents[1]

    record = run_experiment(
        store=Store(root / "data"),
        artifacts_dir=tmp_path,
        k=3,
        generator="llm",
        model="fake",
        judge="fake",
        judge_mode="checklist",
        limit=2,
        client=FakeClient(payload),
    )

    assert record.config.judge_mode == "checklist"
    assert "faithfulness_checklist" not in record.metrics
    assert "faithfulness" not in record.metrics
    assert record.examples[0].checklist is None


def test_quote_must_be_found_in_context() -> None:
    payload = json.dumps(
        {
            "statements": [
                {"text": "one", "quote": "Passage with enough words to verify.", "supported": True},
                {"text": "two", "quote": "absent words that do not occur", "supported": True},
            ]
        }
    )
    judge = ChecklistJudge("m", FakeClient(payload))

    judgment = judge.judge("q", "answer", _hits())

    assert judgment.share == pytest.approx(0.5)
    assert judgment.invalid_quotes == 1
    assert judgment.statements[1].supported is False


def test_absence_marker_is_counted_separately() -> None:
    payload = json.dumps(
        {"statements": [{"text": "no data", "quote": "(no matching passage)", "supported": True}]}
    )
    judge = ChecklistJudge("m", FakeClient(payload))

    judgment = judge.judge("q", "answer", _hits())

    assert judgment.share is None
    assert judgment.absence_claims == 1
    assert judgment.invalid_quotes == 0


def test_verification_can_be_disabled() -> None:
    payload = json.dumps(
        {
            "statements": [
                {"text": "one", "quote": "absent words that do not occur", "supported": True}
            ]
        }
    )
    judge = ChecklistJudge("m", FakeClient(payload), verify_quotes=False)

    judgment = judge.judge("q", "answer", _hits())

    assert judgment.share == pytest.approx(1.0)


def test_absence_claims_do_not_inflate_the_share() -> None:
    payload = json.dumps(
        {
            "statements": [
                {"text": "fact", "quote": "absent words that do not occur", "supported": True},
                {"text": "no data", "quote": "(no matching passage)", "supported": True},
            ]
        }
    )
    judge = ChecklistJudge("m", FakeClient(payload))

    judgment = judge.judge("q", "answer", _hits())

    assert judgment.share == pytest.approx(0.0)
    assert judgment.absence_claims == 1


def test_prompt_fingerprint_tracks_the_prompt() -> None:
    assert PROMPT_HASH == hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()[:12]
