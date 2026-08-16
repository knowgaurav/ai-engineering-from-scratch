"""Limit cascading worker and database demand."""


def forecast(branches, depth, worker_cap, connections):
    requested = sum(branches**level for level in range(depth + 1))
    admitted = min(requested, worker_cap, connections)
    return {
        "requested": requested,
        "admitted": admitted,
        "deferred": requested - admitted,
    }


for depth in (1, 2, 4):
    print(depth, forecast(4, depth, 16, 8))
