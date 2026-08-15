"""Choose models by cost per successful answer."""

from decimal import Decimal

# Illustrative observations from the same evaluation set.
results = [
    ("compact", 80, 100, "0.12"),
    ("large", 96, 100, "0.42"),
    ("routed", 94, 100, "0.25"),
]
for required in [0.8, 0.92, 0.95]:
    candidates = [
        (Decimal(cost) / passed, name)
        for name, passed, total, cost in results
        if passed and passed / total >= required
    ]
    cost, name = min(candidates)
    print(required, name, "USD per correct answer", round(cost, 5))
