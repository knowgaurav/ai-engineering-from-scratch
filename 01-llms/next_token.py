"""Estimate next-token probabilities from counts."""

from collections import Counter, defaultdict

# A tiny bigram model makes conditional probability visible.
corpus = [
    "check the order",
    "cancel the order",
    "check the balance",
    "cancel the order",
]
counts = defaultdict(Counter)
for sentence in corpus:
    words = ["<start>"] + sentence.split() + ["<end>"]
    for a, b in zip(words, words[1:]):
        counts[a][b] += 1
for token in ["<start>", "the", "balance", "unseen"]:
    hist = counts[token]
    print(
        token, {word: n / hist.total() for word, n in hist.items()} or "unknown context"
    )
