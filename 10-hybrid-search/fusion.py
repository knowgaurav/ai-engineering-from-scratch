"""Compare Reciprocal Rank Fusion (RRF) with min-max weighted fusion after filtering."""

from collections import Counter

DENSE = {
    "billing.py::BillingService": 0.92,
    "tasks.py::create_task": 0.86,
    "auth.py::AuthService": 0.42,
    "archive.py::old_task": 0.99,
}
SPARSE = {
    "billing.py::PLAN_LIMIT": 14.2,
    "tasks.py::create_task": 8.4,
    "auth.py::AuthService": 1.2,
    "archive.py::old_task": 18.0,
}
CURRENT = {
    "billing.py::BillingService",
    "tasks.py::create_task",
    "billing.py::PLAN_LIMIT",
    "auth.py::AuthService",
}


def eligible(scores: dict[str, float]) -> dict[str, float]:
    """Apply mandatory metadata/scope filter to every retrieval path before fusion."""
    return {key: score for key, score in scores.items() if key in CURRENT}


def rrf(*channels: dict[str, float], offset: int = 60) -> list[tuple[str, float]]:
    """Score-free rank fusion: sum 1 / (offset + rank) across all channels."""
    result: Counter[str] = Counter()
    for scores in channels:
        ordered = sorted(scores, key=scores.get, reverse=True)
        for rank_pos, key in enumerate(ordered, 1):
            result[key] += 1.0 / (offset + rank_pos)
    return result.most_common()


def minmax(scores: dict[str, float]) -> dict[str, float]:
    """Normalize unbounded scores (such as BM25) to [0, 1] before weighted blending."""
    if not scores:
        return {}
    lo, hi = min(scores.values()), max(scores.values())
    if hi == lo:
        return {key: 1.0 for key in scores}
    return {key: (val - lo) / (hi - lo) for key, val in scores.items()}


def weighted(dense: dict[str, float], sparse: dict[str, float], alpha: float) -> list[tuple[str, float]]:
    """Blend min-max normalized dense and sparse scores: alpha*dense + (1-alpha)*sparse."""
    d_norm = minmax(dense)
    s_norm = minmax(sparse)
    keys = sorted(d_norm.keys() | s_norm.keys())
    return sorted(
        ((key, alpha * d_norm.get(key, 0.0) + (1.0 - alpha) * s_norm.get(key, 0.0)) for key in keys),
        key=lambda pair: -pair[1],
    )


if __name__ == "__main__":
    dense, sparse = eligible(DENSE), eligible(SPARSE)
    print("Filtered dense :", dense)
    print("Filtered sparse:", sparse)
    print("RRF (k=60)     :", [(k, round(s, 4)) for k, s in rrf(dense, sparse)])
    print("Weighted (0.6) :", [(k, round(s, 4)) for k, s in weighted(dense, sparse, 0.6)])
