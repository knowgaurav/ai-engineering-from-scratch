"""Measure recall lost before reranking."""

from fusion import DENSE, SPARSE, eligible, rrf

ranking = rrf(eligible(DENSE), eligible(SPARSE))
relevant = {"billing.py::BillingService", "billing.py::PLAN_LIMIT"}
for k in range(1, len(ranking) + 1):
    pool = {name for name, _ in ranking[:k]}
    hits = pool & relevant
    print(
        k,
        "precision",
        round(len(hits) / k, 2),
        "maximum recall after reranking",
        len(hits) / len(relevant),
    )
