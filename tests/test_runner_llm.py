from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag_eval_bench import cli
from rag_eval_bench.evaluation.runner import run_experiment
from rag_eval_bench.llm import Completion, LLMError
from rag_eval_bench.storage import Store

ROOT = Path(__file__).resolve().parents[1]


class FakeChatClient:
    """Answers as a generator and as a judge, with distinct costs."""

    def __init__(self) -> None:
        self.generator_calls = 0
        self.judge_calls = 0

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 300,
        json_mode: bool = False,
    ) -> Completion:
        if json_mode:
            self.judge_calls += 1
            payload = json.dumps({"faithfulness": 2, "relevance": 1, "reason": "ok"})
            return Completion(payload, model, 100, 20, 0.002)
        self.generator_calls += 1
        return Completion("Answer [1].", model, 200, 30, 0.001)


def test_llm_generator_and_judge_are_recorded(tmp_path: Path) -> None:
    client = FakeChatClient()

    record = run_experiment(
        store=Store(ROOT / "data"),
        artifacts_dir=tmp_path,
        retriever="bm25",
        k=3,
        generator="llm",
        model="fake/generator",
        judge="fake/judge",
        limit=3,
        client=client,
    )

    assert len(record.examples) == 3
    assert client.generator_calls == 3
    assert client.judge_calls == 3
    assert record.metrics["faithfulness"] == pytest.approx(1.0)
    assert record.metrics["judge_relevance"] == pytest.approx(0.5)
    assert record.metrics["cost_rub"] == pytest.approx(0.009)
    assert record.metrics["cost_per_1k_rub"] == pytest.approx(3.0)
    assert record.config.judge_model == "fake/judge"
    assert record.config.limit == 3
    assert "judge:fake/judge" in record.tags
    example = record.examples[0]
    assert example.faithfulness == pytest.approx(1.0)
    assert example.relevance == pytest.approx(0.5)


class FlakyJudgeClient(FakeChatClient):
    """Fails the judge once, then answers normally."""

    def __init__(self) -> None:
        super().__init__()
        self.failures_left = 1

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 300,
        json_mode: bool = False,
    ) -> Completion:
        if json_mode and self.failures_left:
            self.failures_left -= 1
            raise LLMError("temporary judge outage")
        return super().complete(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )


class BrokenClient(FakeChatClient):
    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 300,
        json_mode: bool = False,
    ) -> Completion:
        raise LLMError("model is down")


def test_a_single_judge_failure_does_not_abort_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record = run_experiment(
        store=Store(ROOT / "data"),
        artifacts_dir=tmp_path,
        retriever="bm25",
        k=3,
        generator="llm",
        model="fake/generator",
        judge="fake/judge",
        limit=3,
        client=FlakyJudgeClient(),
    )

    assert record.status == "succeeded"
    assert len(record.examples) == 3
    assert record.metrics["judge_failures"] == 1
    assert record.metrics["generation_failures"] == 0
    failed = record.examples[0]
    assert failed.judge_error is not None and "temporary judge outage" in failed.judge_error
    assert failed.faithfulness is None
    assert record.examples[1].faithfulness == pytest.approx(1.0)
    assert "warning: judge failed" in capsys.readouterr().err


def test_total_generation_failure_aborts_the_run(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="generation failed for every question"):
        run_experiment(
            store=Store(ROOT / "data"),
            artifacts_dir=tmp_path,
            retriever="bm25",
            k=3,
            generator="llm",
            model="fake/generator",
            limit=2,
            client=BrokenClient(),
        )


def test_limit_takes_a_deterministic_prefix(tmp_path: Path) -> None:
    record = run_experiment(
        store=Store(ROOT / "data"),
        artifacts_dir=tmp_path,
        k=3,
        limit=2,
    )

    store = Store(ROOT / "data")
    assert [example.id for example in record.examples] == [
        question.id for question in store.questions[:2]
    ]


def test_extractive_run_has_no_judge_metrics(tmp_path: Path) -> None:
    record = run_experiment(store=Store(ROOT / "data"), artifacts_dir=tmp_path, k=3)

    assert "faithfulness" not in record.metrics
    assert "cost_rub" not in record.metrics


def test_limit_must_be_positive(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="limit"):
        run_experiment(
            store=Store(ROOT / "data"),
            artifacts_dir=tmp_path,
            k=3,
            limit=0,
        )


def test_cli_reports_api_errors(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def failing_run(**kwargs: object) -> object:
        raise LLMError("empty API key")

    monkeypatch.setattr(cli, "run_experiment", failing_run)

    assert cli.main(["run", "--generator", "llm"]) == 2
    assert "empty API key" in capsys.readouterr().err
