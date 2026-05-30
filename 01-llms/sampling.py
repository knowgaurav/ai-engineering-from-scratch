"""A tiny next-token distribution with two possible labels."""

import math
import random
from collections import Counter


def distribution(scores, temperature):
    if temperature < 0:
        raise ValueError("Temperature must be non-negative")
    best = max(scores, key=scores.get)
    if temperature == 0:
        return {word: float(word == best) for word in scores}
    # Subtract the maximum to avoid overflowing exp().
    weights = {
        word: math.exp((value - scores[best]) / temperature)
        for word, value in scores.items()
    }
    total = sum(weights.values())
    return {word: value / total for word, value in weights.items()}


if __name__ == "__main__":
    scores = {"billing": 2.0, "shipping": 1.0}
    rng = random.Random(7)
    for temperature in [0, 0.5, 1, 2]:
        probs = distribution(scores, temperature)
        draws = rng.choices(list(probs), weights=list(probs.values()), k=1000)
        counts = Counter(draws)
        print(
            f"T={temperature:<4} expected={probs['billing']:.1%} observed={counts['billing'] / 1000:.1%}"
        )
