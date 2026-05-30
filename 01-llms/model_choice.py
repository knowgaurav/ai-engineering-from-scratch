"""Select a model under accuracy and context limits."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    name: str
    context: int
    accuracy: float
    latency_ms: int
    unit_cost: float


models = [
    Candidate("small", 4096, 0.88, 260, 0.02),
    Candidate("large", 16384, 0.96, 890, 0.12),
]
for tokens, required in [(2800, 0.85), (3700, 0.85), (2800, 0.94), (16000, 0.90)]:
    feasible = [
        m
        for m in models
        if m.context >= tokens + 600 and m.accuracy >= required and m.latency_ms <= 900
    ]
    best = min(feasible, key=lambda m: m.unit_cost, default=None)
    print(
        tokens,
        "+600 output",
        required,
        best.name if best else "reduce context or abstain",
    )
