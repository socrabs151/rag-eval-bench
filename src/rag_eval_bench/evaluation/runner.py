from __future__ import annotations

import os
import platform
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean

from ..chunking import Chunk, chunk_documents
from ..evaluation.judge import MAX_SCORE, LLMJudge
from ..evaluation.judge_checklist import ChecklistJudge, ChecklistJudgment
from ..generation.base import Generation, Generator
from ..generation.llm import LLMGenerator
from ..generation.mock import ExtractiveGenerator
from ..generation.ollama import OllamaGenerator
from ..llm import ChatModel, PolzaClient
from ..retrieval.base import Retriever, dedup_by_doc
from ..retrieval.bm25 import BM25Retriever
from ..retrieval.dense import DenseRetriever
from ..retrieval.hybrid import HybridRetriever
from ..retrieval.rerank import RERANKER_MODELS, CrossEncoderReranker, Reranker
from ..schemas import ExampleRecord, ExperimentConfig, RunRecord, SeriesPoint, StageRecord
from ..storage import Store
from .metrics import gold_recall_at_k, recall_at_k, reciprocal_rank, token_f1
from .verdicts import parse_verdict


def build_retriever(
    name: str, chunks: Sequence[Chunk], *, dense_model: str | None = None
) -> Retriever:
    if name == "bm25":
        return BM25Retriever(chunks)
    if name == "dense":
        return DenseRetriever(chunks, **({"model_name": dense_model} if dense_model else {}))
    if name == "hybrid":
        dense = DenseRetriever(chunks, **({"model_name": dense_model} if dense_model else {}))
        return HybridRetriever([BM25Retriever(chunks), dense])
    raise ValueError(f"unknown retriever: {name}")


def build_generator(
    name: str, model: str, client: ChatModel | None = None, *, task: str = "qa"
) -> Generator:
    if name == "extractive":
        return ExtractiveGenerator()
    if name == "ollama":
        return OllamaGenerator(model)
    if name == "llm":
        if client is None:
            raise ValueError("the llm generator needs an API client")
        return LLMGenerator(model, client, task=task)
    raise ValueError(f"unknown generator: {name}")


def build_judge(
    name: str | None,
    client: ChatModel | None = None,
    *,
    task: str = "qa",
    mode: str = "holistic",
) -> LLMJudge | ChecklistJudge | None:
    if name is None or name == "none":
        return None
    if client is None:
        raise ValueError("the judge needs an API client")
    if mode == "checklist":
        return ChecklistJudge(name, client)
    if mode != "holistic":
        raise ValueError(f"unknown judge mode: {mode}")
    return LLMJudge(name, client, task=task)


def build_reranker(name: str | None) -> Reranker | None:
    if name is None or name == "none":
        return None
    model_name = RERANKER_MODELS.get(name)
    if model_name is None:
        known = ", ".join(["none", *sorted(RERANKER_MODELS)])
        raise ValueError(f"unknown reranker: {name}; available: {known}")
    return CrossEncoderReranker(model_name)


def run_experiment(
    *,
    store: Store,
    artifacts_dir: Path | str,
    retriever: str = "bm25",
    k: int = 5,
    generator: str = "extractive",
    model: str = "qwen2.5:3b-instruct",
    name: str | None = None,
    chunk_size: int = 400,
    chunk_overlap: int = 50,
    reranker: str | None = None,
    candidates: int = 20,
    dense_model: str | None = None,
    judge: str | None = None,
    judge_mode: str = "holistic",
    limit: int | None = None,
    client: ChatModel | None = None,
) -> RunRecord:
    if not store.corpus:
        raise RuntimeError("no corpus documents found")
    if not store.questions:
        raise RuntimeError("no questions found")
    if k <= 0:
        raise ValueError("k must be positive")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")

    questions = store.questions[:limit] if limit is not None else store.questions
    task = "claim" if "claim" in questions[0].tags else "qa"
    uses_llm = generator == "llm" or judge not in (None, "none")
    if uses_llm and client is None:
        client = PolzaClient.from_env()

    reranker_impl = build_reranker(reranker)
    if reranker_impl is not None and candidates < k:
        raise ValueError("candidates must be greater than or equal to k")
    retrieve_k = max(k, candidates) if reranker_impl is not None else k

    started = datetime.now(UTC)
    chunks = chunk_documents(store.corpus, size=chunk_size, overlap=chunk_overlap)
    retriever_impl = build_retriever(retriever, chunks, dense_model=dense_model)
    generator_impl = build_generator(generator, model, client, task=task)
    judge_impl = build_judge(judge, client, task=task, mode=judge_mode)
    indexed_at = datetime.now(UTC)

    examples: list[ExampleRecord] = []
    has_answers = any(q.expected_answer.strip() for q in questions)
    f1_values: list[float] = []
    recall_values: list[float] = []
    rr_values: list[float] = []
    gold_recall_values: list[float] = []
    latencies: list[int] = []
    retrieval_times: list[int] = []
    rerank_times: list[int] = []
    faithfulness_values: list[float] = []
    relevance_values: list[float] = []
    checklist_values: list[float] = []
    verdict_hits: list[float] = []
    verdict_parsed: list[float] = []
    generation_failures: list[str] = []
    judge_failures: list[str] = []
    costs: list[float] = []
    series_f1: list[SeriesPoint] = []
    series_recall: list[SeriesPoint] = []
    series_mrr: list[SeriesPoint] = []
    series_latency: list[SeriesPoint] = []

    for step, question in enumerate(questions):
        tick = time.perf_counter()
        hits = retriever_impl.search(question.question, retrieve_k)
        retrieval_ms = int((time.perf_counter() - tick) * 1000)

        rerank_ms = 0
        if reranker_impl is not None:
            rerank_tick = time.perf_counter()
            hits = reranker_impl.rerank(question.question, hits, k)
            rerank_ms = int((time.perf_counter() - rerank_tick) * 1000)

        # Metrics score unique documents, so the generator and the judge should
        # also see each document once, not several sibling chunks of it.
        hits = dedup_by_doc(hits)
        retrieved_ids = list(dict.fromkeys(hit.chunk.doc_id for hit in hits))

        generation_error: str | None = None
        try:
            generation = generator_impl.generate(question.question, hits)
        except Exception as error:  # the run must survive one bad example
            generation_error = f"{type(error).__name__}: {error}"
            generation_failures.append(question.id)
            print(
                f"warning: generation failed for {question.id}: {generation_error}",
                file=sys.stderr,
            )
            generation = Generation(text="", latency_ms=0, tokens=0)
        latency = int((time.perf_counter() - tick) * 1000)
        costs.append(generation.cost_rub)

        faithfulness: float | None = None
        relevance: float | None = None
        checklist: float | None = None
        judgment = None
        judge_error: str | None = None
        if judge_impl is not None:
            try:
                judgment = judge_impl.judge(question.question, generation.text, hits)
            except Exception as error:  # the run must survive one bad example
                judge_error = f"{type(error).__name__}: {error}"
                judge_failures.append(question.id)
                print(f"warning: judge failed for {question.id}: {judge_error}", file=sys.stderr)
            else:
                costs.append(judgment.cost_rub)
                if isinstance(judgment, ChecklistJudgment):
                    checklist = judgment.share
                    if checklist is not None:
                        checklist_values.append(checklist)
                else:
                    faithfulness = judgment.faithfulness / MAX_SCORE
                    relevance = judgment.relevance / MAX_SCORE
                    faithfulness_values.append(faithfulness)
                    relevance_values.append(relevance)

        verdict = parse_verdict(generation.text) if generator == "llm" else None
        if question.reference_label and verdict is not None:
            verdict_parsed.append(1.0 if verdict else 0.0)
            verdict_hits.append(1.0 if verdict == question.reference_label else 0.0)

        scored = bool(question.expected_answer.strip())
        f1 = token_f1(generation.text, question.expected_answer) if scored else 0.0
        recall = recall_at_k(retrieved_ids, question.gold_doc_ids, k)
        rr = reciprocal_rank(retrieved_ids, question.gold_doc_ids, cut=k)
        gold_recall = gold_recall_at_k(retrieved_ids, question.gold_doc_ids, k)

        if scored:
            f1_values.append(f1)
        recall_values.append(recall)
        rr_values.append(rr)
        gold_recall_values.append(gold_recall)
        latencies.append(latency)
        retrieval_times.append(retrieval_ms)
        rerank_times.append(rerank_ms)
        examples.append(
            ExampleRecord(
                id=question.id,
                question=question.question,
                expected=question.expected_answer,
                answer=generation.text,
                retrieved_ids=retrieved_ids,
                f1=round(f1, 3),
                faithfulness=round(faithfulness, 3) if faithfulness is not None else None,
                relevance=round(relevance, 3) if relevance is not None else None,
                judge_reason=(
                    getattr(judgment, "reason", None) if judge_impl is not None else None
                ),
                checklist=checklist,
                invalid_quotes=getattr(judgment, "invalid_quotes", None) if judge_impl else None,
                absence_claims=getattr(judgment, "absence_claims", None) if judge_impl else None,
                generation_error=generation_error,
                judge_error=judge_error,
                verdict=verdict,
                reference_label=question.reference_label,
                latency_ms=latency,
            )
        )
        if scored:
            series_f1.append(SeriesPoint(step=step, value=round(mean(f1_values), 3)))
        series_recall.append(SeriesPoint(step=step, value=round(mean(recall_values), 3)))
        series_mrr.append(SeriesPoint(step=step, value=round(mean(rr_values), 3)))
        series_latency.append(SeriesPoint(step=step, value=round(mean(latencies), 0)))

    if generation_failures and len(generation_failures) == len(questions):
        raise RuntimeError("generation failed for every question; check the model client")
    if judge_failures and len(judge_failures) == len(questions):
        raise RuntimeError("judge failed for every question; check the judge model client")

    finished = datetime.now(UTC)
    run_id = _unique_run_id(Path(artifacts_dir), retriever, started)
    total_cost = sum(costs)
    record = RunRecord(
        id=run_id,
        name=name or f"{retriever}-k{k}-{generator}",
        status="succeeded",
        dataset=questions[0].dataset,
        git_sha=_git_sha(),
        environment=_environment(),
        tags=[
            retriever,
            generator,
            *([reranker] if reranker_impl is not None else []),
            *([f"judge:{judge}"] if judge_impl is not None else []),
        ],
        started_at=started,
        finished_at=finished,
        duration_ms=int((finished - started).total_seconds() * 1000),
        config=ExperimentConfig(
            retriever=retriever,
            k=k,
            reranker=reranker if reranker_impl is not None else None,
            generator=generator if generator != "llm" else model,
            prompt="v1",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            candidates=candidates if reranker_impl is not None else 0,
            dense_model=dense_model,
            judge_model=judge if judge_impl is not None else None,
            judge_mode=judge_mode if judge_impl is not None else None,
            judge_version=(
                "checklist-v2"
                if judge_impl is not None and judge_mode == "checklist"
                else ("holistic-v1" if judge_impl is not None else None)
            ),
            seed=0,
            limit=limit,
        ),
        metrics={
            f"recall_at_{k}": round(mean(recall_values), 3),
            f"gold_recall_at_{k}": round(mean(gold_recall_values), 3),
            f"mrr_at_{k}": round(mean(rr_values), 3),
            **({"f1": round(mean(f1_values), 3)} if has_answers else {}),
            **(
                {"faithfulness": round(mean(faithfulness_values), 3)} if faithfulness_values else {}
            ),
            **({"judge_relevance": round(mean(relevance_values), 3)} if relevance_values else {}),
            **(
                {"faithfulness_checklist": round(mean(checklist_values), 3)}
                if checklist_values
                else {}
            ),
            **(
                {
                    "verdict_accuracy": round(mean(verdict_hits), 3),
                    "verdict_parsed": round(mean(verdict_parsed), 3),
                }
                if verdict_hits
                else {}
            ),
            "generation_failures": len(generation_failures),
            "judge_failures": len(judge_failures),
            "retrieval_ms": round(mean(retrieval_times)),
            **({"rerank_ms": round(mean(rerank_times))} if reranker_impl is not None else {}),
            "latency_ms": round(mean(latencies)),
            **({"cost_rub": round(total_cost, 4)} if uses_llm else {}),
            **(
                {"cost_per_1k_rub": round(total_cost / len(examples) * 1000, 2)} if uses_llm else {}
            ),
        },
        series={
            **({"f1": series_f1} if has_answers else {}),
            f"recall_at_{k}": series_recall,
            f"mrr_at_{k}": series_mrr,
            "latency_ms": series_latency,
        },
        stages=[
            StageRecord(name="prepare", status="succeeded", started_at=started),
            StageRecord(
                name="index",
                status="succeeded",
                started_at=started,
                ended_at=indexed_at,
            ),
            StageRecord(
                name="evaluate",
                status="succeeded",
                started_at=indexed_at,
                ended_at=finished,
            ),
        ],
        examples=examples,
    )

    runs_dir = Path(artifacts_dir) / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    target = runs_dir / f"{run_id}.json"
    target.write_text(record.model_dump_json(indent=2), encoding="utf-8")
    return record


def _environment() -> dict[str, str]:
    env = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "processor": platform.processor() or "unknown",
        "cpu_count": str(os.cpu_count() or "unknown"),
    }
    try:
        import torch

        env["torch"] = torch.__version__
    except ImportError:
        pass
    return env


def _git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _unique_run_id(artifacts_dir: Path, retriever: str, started: datetime) -> str:
    base = f"{retriever}-{started:%Y%m%d-%H%M%S}"
    candidate = base
    counter = 2
    while (artifacts_dir / "runs" / f"{candidate}.json").exists():
        candidate = f"{base}-{counter}"
        counter += 1
    return candidate
