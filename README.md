# rag-eval-bench

[![ci](https://github.com/socrabs151/rag-eval-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/socrabs151/rag-eval-bench/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

A reproducible bench for retrieval-augmented generation: retrieval ablations, answer quality,
and a ready-made interface for runs, evals and datasets.

**Status: working prototype with a measured baseline.** BM25, dense and hybrid retrieval plus
cross-encoder reranking run on the bundled demo corpus and on SciFact; verdicts are scored against
the published gold labels (accuracy 0.723 on 300 claims, 31.8 RUB per 1 000); cost, latency and
judge reliability are measured and reported. The judge itself is still experimental, see
[Judge reliability](#verdict-quality-and-judge-reliability).

![frontedge UI: runs on SciFact](assets/frontedge.png)

## Why

Most RAG projects rebuild the same screens: a table of runs, metric curves, a comparison of two
evaluations, a dataset browser. That plumbing is not the research. This repository keeps the
experiment as the product and uses [frontedge](https://github.com/socrabs151/frontedge-ml) as the
interface layer: a FastAPI router with runs, run detail, compare, eval diff and datasets, fed by
three small providers.

The UI is a dependency, not the subject. The subject is: which retrieval configuration is better,
how much does it cost, and can the evaluation be trusted.

## What works

- **BM25** over overlapping character chunks, implemented in pure Python.
- **Dense retrieval** through `sentence-transformers` and **hybrid RRF** over both rankings.
- **Cross-encoder reranking** of the retrieved candidates (`ms-marco-mini` or `bge-base`), with
  retrieval and rerank latency recorded separately.
- **Extractive baseline generator**: returns the context sentence closest to the question, so the
  pipeline is deterministic and runs offline.
- **Ollama generator**: local models through the chat API, used when you pass
  `--generator ollama`.
- **Metrics**: Recall@k, MRR, token F1, exact match; answer metrics are reported only when the
  dataset has reference answers.
- **Experiment runner**: evaluates every question, aggregates metrics and writes one JSON run to
  `artifacts/runs/`.
- **Dataset fetching**: `fetch-data` downloads a public benchmark, verifies every file against a
  pinned SHA-256 and converts it to the store layout.
- **frontedge providers**: runs with server-side filtering, sorting and pagination; evals with
  per-example comparison; datasets with versions, datasheet and provenance.

## Layout

```text
app.py                     uvicorn entry point
frontedge.toml             columns, metrics, baseline, page size
data/                      demo corpus, questions, runs, evals, datasets
datasets/                  fetched public datasets (gitignored)
scripts/build_demo_data.py regenerates data/ from one source of truth
src/rag_eval_bench/
  app.py                   FastAPI + frontedge.mount
  cli.py                   run, serve, fetch-data
  datasets.py              pinned specs, verified download, conversion
  providers/               runs / evals / datasets adapters
  retrieval/               bm25, dense, hybrid (RRF)
  generation/              extractive baseline, Ollama client
  evaluation/              metrics and the experiment runner
  storage.py               JSON store for corpus and runs
tests/                     metrics, chunking, retrieval, providers, API, datasets
```

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# demo corpus, no network
rag-eval-bench run --retriever bm25 --k 5

# public benchmark
rag-eval-bench fetch-data --dataset scifact
rag-eval-bench run --data-dir datasets/scifact --retriever bm25 --k 5

# dense and reranked runs need the optional extra
pip install -e ".[retrieval]"
rag-eval-bench run --data-dir datasets/scifact --retriever hybrid --k 5 \
    --reranker ms-marco-mini --candidates 20

# interface
rag-eval-bench serve
```

Open <http://127.0.0.1:8000/frontedge>. The API lives under `/frontedge/api`.
`artifacts/` is gitignored; the demo runs in `data/runs/` are committed.

Docker is available too: `docker build -t rag-eval-bench .` then
`docker run --rm -p 8000:8000 rag-eval-bench`.

## Datasets

| id | source | size | gold answers | use |
|----|--------|------|--------------|-----|
| `scifact` | [SciFact (BEIR)](https://huggingface.co/datasets/mteb/scifact) | 5 183 abstracts, 300 judged claims | no | retrieval quality |
| `ml-glossary` (bundled) | this repository | 12 notes, 8 questions | yes | smoke tests, UI work |

`fetch-data` pins the upstream commit and the SHA-256 of every file, verifies them before
conversion and writes `manifest.json` next to the data. A changed upstream file fails the fetch
instead of silently changing the numbers. SciFact carries relevance judgements but no reference
answers, so F1 is omitted for it; faithfulness is scored by the judge (see below) and the verdict is
compared with the gold labels.

Licence: SciFact is distributed under CC BY-SA 4.0 (Wadden et al., 2020; BEIR distribution). The
data is downloaded at run time and is not committed here.

### Ablation

`scripts/run_ablation.py` runs four configurations through the public runner and writes
[`reports/scifact-ablation.md`](reports/scifact-ablation.md) together with a JSON copy. The table
below is that report, regenerated as a whole; nothing is typed by hand.

| Retrieval | Recall@5 | MRR@5 | retrieval, ms | rerank, ms | p50, ms | p95, ms |
|---|---:|---:|---:|---:|---:|---:|
| BM25, chunks 200/0 | 0.607 | 0.491 | 203 | — | 196 | 308 |
| BM25, chunks 400/50 | 0.650 | 0.545 | 167 | — | 148 | 275 |
| BM25, chunks 800/100 | 0.713 | 0.578 | 115 | — | 106 | 190 |
| Dense (bge-small-en-v1.5) | 0.747 | 0.645 | 21 | — | 20 | 29 |
| Hybrid (RRF) | 0.730 | 0.630 | 222 | — | 208 | 393 |
| Hybrid + cross-encoder | 0.763 | 0.632 | 221 | 256 | 463 | 654 |

Setup: 300 judged claims, `k=5`, 20 reranker candidates, 400-character chunks with 50 overlap, the
extractive generator. The index build is excluded from the numbers; the machine is CPU-only, so
wall-clock will differ elsewhere.

Chunking moves BM25 as much as the retriever does: 400/50 gives 0.650, 800/100 gives 0.713, and
at that size lexical search matches hybrid. The chunk-size sweep is in the report.

Timings are a clean run on an idle CPU-only machine; the dense index build (573 s) is excluded
from the per-query numbers.

What the numbers say: with the E5 query: / passage: prefixes dense is now ahead of BM25
(0.673 vs 0.650), hybrid RRF beats both first-stage retrievers, and the cross-encoder adds
4.4 recall points at roughly twice the latency. MRR is cut at k, so the column is MRR@5, not
MRR@10 as in earlier drafts of this table.

Full reproduction takes about 30 minutes on CPU:

```powershell
python scripts/run_ablation.py --data-dir datasets/scifact --out reports/scifact-ablation.md
```

These are local reference numbers, not a leaderboard entry: BEIR reports nDCG@10 over full
documents, while here chunking and latency depend on the machine.

## Verdict quality and judge reliability

SciFact ships gold SUPPORT / CONTRADICT / NOINFO labels, so answer quality can be measured
without hand labelling. One hybrid run over all 300 claims, gpt-4o-mini as generator and judge:

| Metric | Value |
|---|---:|
| Recall@5 | 0.703 |
| MRR@5 | 0.604 |
| Verdict accuracy | 0.723 |
| Parsed verdicts | 300 / 300 |
| Faithfulness (judge) | 0.83 |
| Relevance (judge) | 0.93 |
| Cost | 9.55 RUB, 31.8 RUB per 1 000 claims |
| Latency | 2.8 s per claim |

Confusion, gold rows against predicted columns:

| gold \ predicted | SUPPORT | CONTRADICT | NOINFO |
|---|---:|---:|---:|
| SUPPORT | 84 | 9 | 31 |
| CONTRADICT | 2 | 45 | 17 |
| NOINFO | 12 | 12 | 88 |

Judge reliability measured three ways without human labels, plus one small human calibration sample.
A holistic 0-2 judge first, then a
sentence-level checklist judge, then the same checklist with every quote verified against the
context:

| Check | Holistic judge | Checklist, quotes verified |
|---|---|---|
| Second model on the same answers (kappa) | -0.14 | 0.19 |
| Self-consistency, 3 passes at temperature 0.7 (kappa) | — | 0.29 |
| Planted errors, swapped contexts (detection recall) | — | 0.71 |
| Planted errors, context removed (detection recall) | — | 0.79 |
| Quotes rejected as not found in the context | — | 0 % |

Quote verification tripled planted-error detection (0.14 to 0.50 on swapped contexts, 0.43 to 0.57
with no context), but agreement is still far from the 0.6 target and the answer-level stability
dropped. The remaining support with an empty context comes from statements about missing
information, which are counted separately. The judge is a serious attempt, not yet a measuring
instrument: judge metrics stay experimental, the headline number stays the verdict accuracy
against gold labels. The first human check explains the gap: 21 statements were labelled by hand (on machine
translation, originals available). Twelve of fourteen positive judgements rested on the absence
marker, so kappa was 0.17. With absence claims excluded from the score, kappa is **0.31** and
accuracy 0.76, and the judge stops inflating. It becomes a measuring instrument only when kappa
reaches 0.6 on at least 100 labels, with an anchored rubric; until then judge metrics stay
experimental.

Full v2 run on all 300 claims (hybrid, gpt-4o-mini, checklist judge): faithfulness share
**0.701**, verdict accuracy 0.723, cost 10.50 RUB (34.99 per 1 000), 3.1 s per claim.
The share is not comparable with the holistic 0.83 above: different unit and denominator.
Report: [reports/scifact-v2.md](reports/scifact-v2.md).

Human calibration on 21 statements: kappa 0.17 as produced, 0.31 once absence claims are excluded,
accuracy 0.76; the labels were made on machine-translated text, the reproduction command is
python scripts/calibrate_human.py. Report:
[reports/judge-calibration.md](reports/judge-calibration.md).

Reports: [reports/scifact-verdicts.md](reports/scifact-verdicts.md),
[reports/judge-agreement.md](reports/judge-agreement.md),
[reports/judge-reliability.md](reports/judge-reliability.md),
[reports/judge-empty-context.md](reports/judge-empty-context.md),
[reports/perturbation.md](reports/perturbation.md).

## How the evaluation works

For every question the runner retrieves `k` chunks, generates an answer and records:

- `recall_at_5`: whether a gold document reached the top 5;
- `mrr_at_5`: the reciprocal rank of the first gold document, cut at k;
- `f1`: token overlap between the answer and the expected answer, when one exists;
- `retrieval_ms` and `rerank_ms`: mean stage latency, recorded when a reranker is used;
- `latency_ms`: retrieval, reranking and generation together.

Aggregates are means over questions; the series are cumulative means by step, so the run detail
has a curve. Every example keeps the question, both answers, the retrieved document ids and its
score, which is what the eval diff screen compares row by row.

`faithfulness` is reserved for the judge stage: the demo data stores a value from a previous
annotation pass, the runner writes `0.0` until a judge is connected.

## Frontedge feedback

Findings about the dependency are logged in
a local findings log (not published): each entry has a minimal reproduction,
a workaround and a proposed change. To file one upstream:

```powershell
python scripts/file_frontedge_issue.py --entry F-002 --dry-run
python scripts/file_frontedge_issue.py --entry F-002
```

The helper targets `socrabs151/frontedge-ml` and uses `GITHUB_TOKEN` or the stored git credential.
After filing, put the issue URL into the `Upstream` column of the log.

## Roadmap

1. A judge rubric with anchored examples, then a human-labelled subset to calibrate it;
   the current inter-judge kappa shows the 0-2 scale is not yet shared between models.
2. Token-based chunking and a larger dense encoder, re-measured with the same ablation.
3. A generator matrix (local 1.5B–7B and one hosted model) with token cost per 1 000 claims.
4. Tracing and per-stage cost for the generation pipeline.
5. Corpus ingestion for a real document collection and dataset versioning.

## Notes

- `frontedge` is pinned to `0.5.x` (public beta). Keep the providers behind this repository's
  thin adapters, so a library change stays local.
- Python 3.11+; the demo needs no GPU and no network.
- For local models on Windows/AMD, Ollama is optional. The extractive baseline always works.
- A large model cache does not belong on a small system drive: point `HF_HOME` and
  `OLLAMA_MODELS` at a data disk.
