# Judge reliability: openai/gpt-4o-mini vs deepseek/deepseek-v3.2

- examples: 24
- quotes rejected as not found in context: 2 of 33 (0.061)
- cost: 3.65 RUB

## Self-consistency (temperature 0.7, repeated passes)

- mean standard deviation of the supported share: 0.121
- share of examples stable within 0.1: 0.583
- kappa between passes on fully supported: 0.395

## Second model on the same answers

- kappa on fully supported: 0.339
- accuracy: 0.75
- mean absolute gap of the supported share: 0.226

## Planted errors (swapped contexts)

- supported share, real contexts: 0.637
- supported share, swapped contexts: 0.286
- detection recall (drop > 0.2): 0.5
