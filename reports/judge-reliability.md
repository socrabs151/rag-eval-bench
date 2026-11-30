# Judge reliability: openai/gpt-4o-mini vs deepseek/deepseek-v3.2

- examples: 14
- quotes rejected as not found in context: 0 of 34 (0.0)
- cost: 2.6 RUB

## Self-consistency (temperature 0.7, repeated passes)

- mean standard deviation of the supported share: 0.148
- share of examples stable within 0.1: 0.5
- kappa between passes on fully supported: 0.286

## Second model on the same answers

- kappa on fully supported: 0.186
- accuracy: 0.643
- mean absolute gap of the supported share: 0.286

## Planted errors (swapped contexts)

- supported share, real contexts: 0.696
- supported share, swapped contexts: 0.0
- detection recall (drop > 0.2): 0.714
