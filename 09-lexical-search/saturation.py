"""Trace diminishing returns from repeated matches."""

from bm25 import rank

docs = {str(n): ("quota " * n + "padding " * (20 - n)) for n in (1, 2, 4, 8, 16)}
for k in (0.3, 1.5, 5):
    scores = dict(rank("quota", docs, k1=k))
    print(
        "k1",
        k,
        "multiples of one match",
        [round(scores[row] / scores["1"], 2) for row in docs],
    )
