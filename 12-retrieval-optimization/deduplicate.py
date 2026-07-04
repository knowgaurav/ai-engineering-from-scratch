"""Measure word-set overlap. Shingles could also capture local word order."""

import random


def jaccard(a, b):
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def minhash_similarity(a, b, trials=256):
    if not a or not b:
        return float(a == b)
    rng = random.Random(12)
    vocabulary = sorted(a | b)
    matches = 0
    # Random ranks emulate shared random permutations for this tiny vocabulary.
    for _ in range(trials):
        order = rng.sample(vocabulary, len(vocabulary))
        ranks = {word: i for i, word in enumerate(order)}
        matches += min(a, key=ranks.get) == min(b, key=ranks.get)
    return matches / trials


if __name__ == "__main__":
    original = set("return item within thirty days".split())
    edited = set("return item within seven days".split())
    print("Exact:", round(jaccard(original, edited), 3))
    print("Estimated:", minhash_similarity(original, edited))
    print("Review changed terms:", sorted(original ^ edited))
