"""Probe recovery after a circuit opens."""

from breaker import Breaker

breaker = Breaker(threshold=2, cooldown_s=10)
for now, success in [(0, False), (1, False), (4, True), (11, True), (12, True)]:
    allowed, state = breaker.allow(now)
    result = breaker.record(now, success) if allowed else "skip provider"
    print(now, state, result)
