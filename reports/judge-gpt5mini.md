# Second judge output

Intermediate artifact produced by `scripts/rejudge.py`:

```
python scripts/rejudge.py \
  --run artifacts/runs/<run>.json \
  --judge openai/gpt-5-mini \
  --limit 120 \
  --max-tokens 1500 \
  --out reports/judge-gpt5mini.json
```

- source answers: the full hybrid run on SciFact (300 claims), first 120 examples
- judge model: `openai/gpt-5-mini`, reasoning tokens included in the budget
- fields per example: faithfulness and relevance on the 0-2 scale, plus the reason

The file is consumed by `scripts/compare_judges.py`, which computes inter-judge
agreement; the result is in [`judge-agreement.md`](judge-agreement.md). It is a
raw input to that report, not a report of its own, so it has no separate numbers.
