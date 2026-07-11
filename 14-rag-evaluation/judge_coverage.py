"""Report missing judge scores and bounds."""

from math import isnan
from statistics import mean


def summarize(scores):
    valid = [s for s in scores if not isnan(s)]
    n = len(scores)
    return {
        "coverage": len(valid) / n,
        "valid_mean": mean(valid) if valid else None,
        "possible_mean": (sum(valid) / n, (sum(valid) + n - len(valid)) / n),
    }


for experiment in [[1.0, 1.0, float("nan"), float("nan")], [0.8, 0.8, 0.9, 0.9]]:
    print(summarize(experiment))
