"""Exact search vs bounded graph traversal and HNSW layer distribution."""

import math
import random
from heapq import heappop, heappush
from math import dist

POINTS = {"a": (0, 0), "b": (3, 0), "c": (2, 3), "d": (5, 1), "e": (5, 0)}
EDGES = {"a": "bc", "b": "a", "c": "ad", "d": "ce", "e": "d"}


def walk(query, budget):
    """Best-first walk on a fixed graph showing how tight budgets miss optimal nodes."""
    frontier = [(dist(query, POINTS["a"]), "a")]
    seen = {"a"}
    visited = []
    while frontier and len(visited) < budget:
        gap, node = heappop(frontier)
        visited.append((gap, node))
        for neighbor in EDGES[node]:
            if neighbor not in seen:
                seen.add(neighbor)
                heappush(frontier, (dist(query, POINTS[neighbor]), neighbor))
    return min(visited)[1], [node for _, node in visited]


def sample_hnsw_layers(n: int = 10_000, m: int = 16, seed: int = 42) -> dict[int, int]:
    """Simulate HNSW level assignment l = floor(-ln(U) / ln(M))."""
    rng = random.Random(seed)
    ml = 1.0 / math.log(m)
    counts: dict[int, int] = {}
    for _ in range(n):
        max_level = int(-math.log(max(rng.random(), 1e-12)) * ml)
        for level in range(max_level + 1):
            counts[level] = counts.get(level, 0) + 1
    return counts


def recall_at_k_demo(n: int = 200, dims: int = 16, k: int = 5, seed: int = 7) -> None:
    """Compare exact cosine top-k against random-neighbor graph walk across ef budgets."""
    rng = random.Random(seed)

    def unit_vec():
        vec = [rng.gauss(0, 1) for _ in range(dims)]
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec]

    vectors = [unit_vec() for _ in range(n)]
    query = unit_vec()

    # Build a small proximity graph (each node links to 4 nearest + 2 long-range peers).
    graph: list[list[int]] = []
    for i, vec in enumerate(vectors):
        peers = sorted(
            (sum(a * b for a, b in zip(vec, vectors[j])), j)
            for j in range(n)
            if j != i
        )
        nearest = [j for _, j in peers[-4:]]
        long_range = rng.sample([j for j in range(n) if j != i and j not in nearest], 2)
        graph.append(nearest + long_range)

    exact_top = {
        idx
        for idx, _ in sorted(
            enumerate(sum(a * b for a, b in zip(query, v)) for v in vectors),
            key=lambda item: -item[1],
        )[:k]
    }

    print(f"\n=== Exact vs bounded graph search (N={n}, dims={dims}, k={k}) ===")
    for ef in (10, 25, 60):
        frontier = [(-sum(a * b for a, b in zip(query, vectors[0])), 0)]
        seen = {0}
        evaluated: list[tuple[float, int]] = []
        while frontier and len(evaluated) < ef:
            neg_sim, node = heappop(frontier)
            evaluated.append((-neg_sim, node))
            for nb in graph[node]:
                if nb not in seen:
                    seen.add(nb)
                    sim = sum(a * b for a, b in zip(query, vectors[nb]))
                    heappush(frontier, (-sim, nb))
        approx_top = {node for _, node in sorted(evaluated, reverse=True)[:k]}
        recall = len(exact_top & approx_top) / k
        print(f"  ef_budget={ef:>2} | visited={len(evaluated):>2}/{n} | recall@{k}={recall:.2f}")


if __name__ == "__main__":
    q = (5, 0)
    print("=== Hand-built graph walk ===")
    print("  Exact nearest:", min(POINTS, key=lambda key: dist(q, POINTS[key])))
    for budget in (2, 5):
        print(f"  Visited budget {budget}:", walk(q, budget))

    print("\n=== Simulated HNSW layer density (N=10,000, M=16) ===")
    for level, count in sorted(sample_hnsw_layers().items()):
        print(f"  Layer {level}: {count:>5} nodes ({count / 100:.2f}%)")

    recall_at_k_demo()
