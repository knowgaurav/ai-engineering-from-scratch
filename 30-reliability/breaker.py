"""End-to-end reliability walkthrough: retries, jitter, breaker, fallback and caps.

All timings, failures and pool limits are locally simulated with a virtual clock.
"""

import random
from dataclasses import dataclass


@dataclass
class Breaker:
    failures: int = 0
    retry_at: float = 0.0
    threshold: int = 2
    cooldown_s: float = 10.0

    def allow(self, now):
        if now < self.retry_at:
            return False, "open"
        return True, "half_open" if self.failures >= self.threshold else "closed"

    def record(self, now, ok):
        if ok:
            was_probing = self.failures >= self.threshold
            self.failures = 0
            return "probe succeeded: closed" if was_probing else "ok"
        self.failures += 1
        if self.failures >= self.threshold:
            self.retry_at = now + self.cooldown_s
            return f"opened until t={self.retry_at:.0f}s"
        return "transient failure"


def retry_delay(attempt, rng, retry_after=None, base=0.5, cap=4.0):
    """Respect provider Retry-After header; otherwise apply exponential backoff + full jitter."""
    if retry_after is not None:
        return float(retry_after)
    window = min(cap, base * (2 ** attempt))
    return round(rng.uniform(0.0, window), 2)


def dispatch_request(now, breaker, primary_outcomes, fallback_ok, allow_degraded, rng):
    """Trace one request through timeout/429 retry, breaker, fallback cascade and stopping."""
    allowed, state = breaker.allow(now)
    if not allowed:
        return _choose_fallback("circuit_open", fallback_ok, allow_degraded)

    last_error = None
    for attempt, outcome in enumerate(primary_outcomes):
        if outcome["status"] == 200:
            note = breaker.record(now, True)
            return f"primary ok ({note}) via {state} on attempt {attempt + 1}"
        last_error = outcome["status"]
        note = breaker.record(now, False)
        if attempt + 1 < len(primary_outcomes):
            delay = retry_delay(attempt, rng, retry_after=outcome.get("retry_after"))
            print(f"  attempt {attempt + 1} -> {last_error} ({note}); sleep {delay}s")
            now += delay
            allowed, _ = breaker.allow(now)
            if not allowed:
                return _choose_fallback(f"primary_{last_error}_opened_breaker", fallback_ok, allow_degraded)
    return _choose_fallback(f"primary_{last_error}_exhausted", fallback_ok, allow_degraded)


def _choose_fallback(reason, fallback_ok, allow_degraded):
    if fallback_ok:
        return f"{reason} -> fallback_sonnet ok (eval-verified prompt)"
    if allow_degraded:
        return f"{reason} -> degraded short reply (chat feature)"
    return f"{reason} -> 503 clean failure (strict accuracy task; no degraded guess)"


class ConcurrencyGate:
    """Shared global concurrency cap across agents so bursts cannot starve user traffic."""

    def __init__(self, limit):
        self.limit = limit
        self.in_flight = 0

    def try_acquire(self, label):
        if self.in_flight >= self.limit:
            return f"429 backpressure for {label}: {self.in_flight}/{self.limit} slots busy"
        self.in_flight += 1
        return f"admitted {label}: {self.in_flight}/{self.limit}"


if __name__ == "__main__":
    rng = random.Random(4)
    breaker = Breaker(threshold=2, cooldown_s=10.0)

    print("1) Primary hits 429 (with Retry-After) then timeout -> opens breaker -> fallback:")
    print(
        " ",
        dispatch_request(
            now=0.0,
            breaker=breaker,
            primary_outcomes=[{"status": 429, "retry_after": 1.5}, {"status": 504}],
            fallback_ok=True,
            allow_degraded=True,
            rng=rng,
        ),
    )

    print("2) Breaker still open at t=3s; strict math/policy task refuses degraded fallback:")
    print(
        " ",
        dispatch_request(
            now=3.0,
            breaker=breaker,
            primary_outcomes=[{"status": 200}],
            fallback_ok=False,
            allow_degraded=False,
            rng=rng,
        ),
    )

    print("3) Half-open recovery probe after cooldown at t=15s:")
    print(
        " ",
        dispatch_request(
            now=15.0,
            breaker=breaker,
            primary_outcomes=[{"status": 200}],
            fallback_ok=True,
            allow_degraded=True,
            rng=rng,
        ),
    )

    print("4) Shared global concurrency gate:")
    gate = ConcurrencyGate(limit=2)
    for worker in ("agent-a", "agent-b", "agent-c"):
        print(" ", gate.try_acquire(worker))
