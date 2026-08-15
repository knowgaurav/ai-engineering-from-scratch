---
aliases: ["30 · Reliability and Fault Tolerance", "Circuit breaker"]
tags: [ai/production]
---

# 30 · Reliability and Fault Tolerance

Rate limits and provider outages are *when*, not *if*. Waiting requests occupy workers, and unbounded retries multiply load into retry storms that exhaust connection pools and starve healthy user traffic.

![When to pause retries](diagrams/30-reliability-concept.png)

> [!question]- What happens if the first probe after cooldown fails?
> The breaker reopens for another cooldown. Keep ordinary calls away from the failing service and use an approved fallback if one is available.

[Visual review](../Visual-Review.md#Chapter%2030%20%C2%B7%20Reliability%20and%20Fault%20Tolerance) · [Worked example](../Python.md#30-03)

## Topics and examples

> [!example]- Six examples at a glance
> ![Reliability · six safeguards](diagrams/30-reliability-examples.png)
>
> **Open code** · [01](../Python.md#30-01) · [02](../Python.md#30-02) · [03](../Python.md#30-03) · [04](../Python.md#30-04) · [05](../Python.md#30-05) · [06](../Python.md#30-06)

1. [Compare layered retries with a shared budget](../Python.md#30-01) · [retry_budget.py](retry_budget.py)
2. [Spread retries after simultaneous failures](../Python.md#30-02) · [jitter.py](jitter.py)
3. [Probe recovery after a circuit opens](../Python.md#30-03) · [half_open.py](half_open.py)
4. [Bound in-flight work with a semaphore](../Python.md#30-04) · [backpressure.py](backpressure.py)
5. [Choose fallback or graceful degradation](../Python.md#30-05) · [breaker.py](breaker.py)
6. **[Retry transient LangGraph node failures selectively](../Python.md#30-06)** · [retry_graph.py](retry_graph.py)

`RetryPolicy` retries timeouts. Invalid symbols fail on the first attempt. [All examples](../Python.md#ch30)

## Revision notes

### Respond according to the failure

| Signal | Response |
|---|---|
| Invalid arguments | Fix the request; never blindly retry |
| Rate limit (`429`) | Respect `Retry-After` / quota headers and throttle admission |
| Timeout or transient `5xx` | Bounded retry with exponential backoff + full jitter |
| Persistent outage or runaway loop | Open circuit breaker; switch to approved fallback or fail cleanly |

Sample full jitter between zero and the backoff cap. Retry at one layer. Three attempts at each of three layers can produce 27 calls.

![Reliability and Fault Tolerance · worked example](diagrams/flow.svg)

### Fallbacks, breakers and isolation

Use a priority-ordered model cascade (for example, `Opus → Sonnet → GPT-4o` for quality, or `Sonnet → Opus` for cost). Because models behave differently, tune each fallback prompt and verify it against evals. Decide per feature whether degradation is acceptable: a chat assistant can return a shorter reply, whereas strict math or policy reasoning should return a clean unavailable error rather than guess.

Enforce a **global concurrency cap** across agents—per-agent limits fail when a swarm launches together. Isolate agent traffic behind separate database connection pools, read replicas and per-agent RBAC roles so a runaway agent can be circuit-broken without affecting user traffic.

In the [portfolio run](../27-skills/Portfolio.md), the same receipt arrives twice. Deduplicate by call ID. A new provider call, even for the same task, consumes budget again.

## Interview questions

**How does a circuit breaker recover?**  
After a cooldown, allow a limited half-open probe; close on success or reopen immediately on failure.

**Why must fallback models have their own prompts and evals?**  
Different models follow instructions differently; an unverified fallback can silently fail quality or safety checks.

**How do you protect databases from agent retry storms?**  
Cap retries, enforce a global concurrency limit, isolate agent pools/read replicas and disable runaway agent RBAC users.

## Quick revision

- Respect rate-limit headers and add full jitter.
- Retry selectively at one layer only.
- Verify every fallback model with evals, or fail cleanly.
- Enforce global concurrency limits and isolated agent DB pools.

**Related** · [Advanced Tool Calling](../05-tool-orchestration/README.md) · [Production Gotchas](../33-production-gotchas/README.md)

---

[← Previous](../29-agent-safety/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../31-cost-and-latency/README.md)
