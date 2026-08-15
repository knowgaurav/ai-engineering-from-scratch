"""Compare layered retries with a shared budget."""

from math import prod


def attempts(limits, deadline, latency):
    if latency <= 0:
        raise ValueError("Positive attempt duration required")
    return min(prod(limits), deadline // latency)


for settings in [(3, 3, 3), (1, 1, 3)]:
    print(
        settings,
        "maximum calls",
        prod(settings),
        "calls within 2s",
        attempts(settings, 2000, 250),
    )
