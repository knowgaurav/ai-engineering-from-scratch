"""Contrast common and rare term weights."""

from math import log
from bm25 import SAMPLE_REPO, build_postings

docs = {p.name: p.read_text() for p in SAMPLE_REPO.glob("*.py")}
postings, sizes = build_postings(docs)
for term in ["def", "permission_denied", "refund_window_days"]:
    matches = postings[term]
    if not matches:
        continue
    idf = log(len(docs) / len(matches))
    print(
        term,
        "idf",
        round(idf, 3),
        {doc: round(tf / sizes[doc] * idf, 4) for doc, tf in matches.items()},
    )
