# Judge v2 end-to-end: hybrid-20261130-171421

Hybrid retrieval, gpt-4o-mini as generator and checklist judge, 300 claims, k=5.

| Metric | Value |
|---|---:|
| Recall@5 | 0.713 |
| MRR@5 | 0.604 |
| Verdict accuracy | 0.723 |
| Faithfulness, checklist share | 0.701 |
| Cost | 10.4976 RUB (34.99 per 1 000) |
| Latency | 3118.0 ms per claim |

Quote and absence counters were added to the schema after this run, so the artifact
does not carry them; the next run records both per example.
