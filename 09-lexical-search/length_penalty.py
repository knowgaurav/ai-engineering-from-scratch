"""Isolate the BM25 length penalty."""

from bm25 import rank

docs = {
    "short": "refund issued",
    "long": "refund issued " + "confirmation " * 40,
    "other": "invoice total",
}
for b in (0, 0.5, 1):
    scores = dict(rank("refund", docs, b=b))
    print("b", b, "short / long score", round(scores["short"] / scores["long"], 2))
