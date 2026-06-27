"""Intersect posting lists for exact identifiers."""

from bm25 import SAMPLE_REPO, build_postings, words

docs = {p.name: p.read_text() for p in sorted(SAMPLE_REPO.glob("*.py"))}
postings, _ = build_postings(docs)
for query in ["permission_denied", "permission_denied create_task", "unknown_symbol"]:
    hits = set(docs)
    for term in words(query):
        print(term, dict(postings.get(term, {})))
        hits.intersection_update(postings.get(term, {}))
    print("All terms:", sorted(hits))
