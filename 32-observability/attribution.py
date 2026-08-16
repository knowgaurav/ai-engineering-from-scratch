"""Allocate spend by feature and model."""

from collections import Counter
from trace_cost import TRACE_SPANS

costs = Counter()
tokens = Counter()
for _, _, step, model, _, _, inputs, cached, outputs, micros, _ in TRACE_SPANS:
    costs[model] += micros
    tokens.update({"fresh": inputs - cached, "cached": cached, "output": outputs})
print("Token classes", tokens)
for name, value in costs.most_common():
    print(name, value, "micro-USD", round(value / costs.total() * 100, 1), "%")
