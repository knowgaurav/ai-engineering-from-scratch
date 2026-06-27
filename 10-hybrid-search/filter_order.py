"""Compare filtering before and after top K."""

from fusion import DENSE, SPARSE, eligible, rrf

for k in (1, 2, 3):
    early = rrf(eligible(DENSE), eligible(SPARSE))[:k]
    late = eligible(dict(rrf(DENSE, SPARSE)[:k]))
    print("k", k, "prefilter", [name for name, _ in early], "postfilter", list(late))
