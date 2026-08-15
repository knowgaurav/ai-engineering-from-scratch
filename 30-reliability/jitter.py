"""Spread retries after simultaneous failures."""

from breaker import retry_delay
from collections import Counter
from random import Random

rng = Random(7)
for attempt in range(4):
    delays = [retry_delay(attempt, rng) for _ in range(40)]
    bins = Counter(int(t * 10) for t in delays)
    print(
        attempt,
        "peak calls per 100ms bucket",
        max(bins.values()),
        "without jitter",
        len(delays),
    )
print("Explicit delay", retry_delay(0, rng, retry_after=7))
