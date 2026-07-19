"""Minimal one-dimensional Isolation Forest with deterministic sampling."""

import math
from random import Random
from statistics import mean


def adjustment(n):
    """Expected extra path length at a leaf containing n samples."""
    if n < 2:
        return 0
    return 2 * sum(1 / i for i in range(1, n)) - 2 * (n - 1) / n


def grow(points, depth, rng):
    lo, hi = min(points), max(points)
    if lo == hi or depth == 0:
        return len(points)
    pivot = rng.uniform(lo, hi)
    if pivot == hi:
        pivot = lo
    left = [x for x in points if x <= pivot]
    right = [x for x in points if x > pivot]
    return pivot, grow(left, depth - 1, rng), grow(right, depth - 1, rng)


def path_length(tree, x):
    if isinstance(tree, int):
        return adjustment(tree)
    split, left, right = tree
    return 1 + path_length(left if x <= split else right, x)


def score(points, size=32, trees=100, seed=17):
    if not 2 <= size <= len(points) or trees < 1:
        raise ValueError("Need at least two samples and a nonempty forest")
    rng = Random(seed)
    forest = [
        grow(rng.sample(points, size), math.ceil(math.log2(size)), rng) for _ in range(trees)
    ]
    for x in points:
        depth = mean(path_length(t, x) for t in forest)
        yield x, depth, 2 ** (-depth / adjustment(size))


if __name__ == "__main__":
    rng = Random(3)
    samples = [rng.gauss(0, 1) for _ in range(100)] + [-14, 18]
    ranked = sorted(score(samples), key=lambda row: -row[2])
    print("Value / mean path length / anomaly score")
    for row in ranked[:5]:
        print(*(round(v, 3) for v in row))
    print(
        "Top two contain both injected outliers:", {x for x, _, _ in ranked[:2]} == {-14, 18}
    )
