# Judge reliability: openai/gpt-4o-mini vs deepseek/deepseek-v3.2

- examples: 24
- cost: 3.67 RUB

## Self-consistency (temperature 0.7, repeated passes)

- mean standard deviation of the supported share: 0.078
- share of examples stable within 0.1: 0.75
- kappa between passes on fully supported: 0.657

## Second model on the same answers

- kappa on fully supported: 0.357
- accuracy: 0.75
- mean absolute gap of the supported share: 0.147

## Planted errors (swapped contexts)

- supported share, real contexts: 0.837
- supported share, swapped contexts: 0.795
- detection recall (drop > 0.2): 0.143
