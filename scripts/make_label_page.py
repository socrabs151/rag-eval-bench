"""Build a local labelling page for statement-level faithfulness.

The page shows one statement at a time with the retrieved context; the judge's
answers stay in a separate file so they cannot anchor the labeler.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_eval_bench.chunking import Chunk  # noqa: E402
from rag_eval_bench.evaluation.judge_checklist import ChecklistJudge  # noqa: E402
from rag_eval_bench.llm import PolzaClient  # noqa: E402
from rag_eval_bench.retrieval.base import RetrievedChunk  # noqa: E402
from rag_eval_bench.schemas import RunRecord  # noqa: E402
from rag_eval_bench.storage import Store  # noqa: E402

RUN = ROOT / "artifacts/runs/hybrid-20261129-111747.json"
OUT = ROOT / "docs/labels"
JUDGE_MODEL = "openai/gpt-4o-mini"
PER_GROUP = 10
SEED = 7


def main() -> int:
    run = RunRecord.model_validate_json(RUN.read_text(encoding="utf-8"))
    store = Store(ROOT / "datasets/scifact")
    texts = {doc.id: (doc.title, doc.text) for doc in store.corpus}

    rng = random.Random(SEED)
    informative = [e for e in run.examples if e.verdict in ("SUPPORT", "CONTRADICT")]
    neutral = [e for e in run.examples if e.verdict == "NOINFO"]
    sample = rng.sample(informative, PER_GROUP) + rng.sample(neutral, PER_GROUP)

    judge = ChecklistJudge(JUDGE_MODEL, PolzaClient.from_env())
    items: list[dict[str, str]] = []
    judge_rows: dict[str, dict[str, object]] = {}
    for example in sample:
        hits = [
            RetrievedChunk(
                chunk=Chunk(
                    id=f"{doc_id}#0",
                    doc_id=doc_id,
                    title=texts[doc_id][0],
                    text=texts[doc_id][1],
                ),
                score=0.0,
            )
            for doc_id in example.retrieved_ids
            if doc_id in texts
        ]
        judgment = judge.judge(example.question, example.answer, hits)
        context = "\n\n".join(f"[{hit.chunk.title}] {hit.chunk.text}" for hit in hits)[:1800]
        for index, statement in enumerate(judgment.statements):
            sid = f"{example.id}:{index}"
            items.append(
                {
                    "id": sid,
                    "claim": example.question,
                    "statement": statement.text,
                    "context": context,
                }
            )
            judge_rows[sid] = {"supported": statement.supported, "quote": statement.quote}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "judge.json").write_text(
        json.dumps(judge_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    template = (ROOT / "scripts/label_page.html").read_text(encoding="utf-8")
    page = template.replace("__DATA__", json.dumps(items, ensure_ascii=False))
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print(f"{len(items)} statements from {len(sample)} examples -> {OUT / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
