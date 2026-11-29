"""Re-judge existing answers with another model, keeping the answers fixed.

    python scripts/rejudge.py --run artifacts/runs/<run>.json \
        --judge openai/gpt-5-mini --out reports/judge-b.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_eval_bench.chunking import Chunk  # noqa: E402
from rag_eval_bench.evaluation.judge import LLMJudge  # noqa: E402
from rag_eval_bench.llm import PolzaClient  # noqa: E402
from rag_eval_bench.retrieval.base import RetrievedChunk  # noqa: E402
from rag_eval_bench.schemas import RunRecord  # noqa: E402
from rag_eval_bench.storage import Store  # noqa: E402


def contexts_for(example: object, texts: dict[str, tuple[str, str]]) -> list[RetrievedChunk]:
    hits = []
    for doc_id in example.retrieved_ids:  # type: ignore[attr-defined]
        title, text = texts.get(doc_id, (doc_id, ""))
        hits.append(
            RetrievedChunk(
                chunk=Chunk(id=f"{doc_id}#0", doc_id=doc_id, title=title, text=text),
                score=0.0,
            )
        )
    return hits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--judge", required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("datasets/scifact"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-tokens", type=int, default=800)
    args = parser.parse_args(argv)

    run = RunRecord.model_validate_json(args.run.read_text(encoding="utf-8"))
    store = Store(args.data_dir)
    texts = {doc.id: (doc.title, doc.text) for doc in store.corpus}
    task = "claim" if "claim" in store.questions[0].tags else "qa"
    judge = LLMJudge(args.judge, PolzaClient.from_env(), task=task, max_tokens=args.max_tokens)

    examples = run.examples[: args.limit] if args.limit else run.examples
    scores: dict[str, dict[str, object]] = {}
    cost = 0.0
    for index, example in enumerate(examples, start=1):
        judgment = judge.judge(example.question, example.answer, contexts_for(example, texts))
        cost += judgment.cost_rub
        scores[example.id] = {
            "faithfulness": judgment.faithfulness,
            "relevance": judgment.relevance,
            "reason": judgment.reason,
        }
        if index % 20 == 0:
            print(f"{index}/{len(examples)}", flush=True)

    payload = {
        "run": run.id,
        "judge": args.judge,
        "cost_rub": round(cost, 4),
        "examples": scores,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"written {args.out}: {len(scores)} examples, {cost:.2f} RUB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
