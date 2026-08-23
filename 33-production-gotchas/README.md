---
aliases: ["33 · Production Gotchas", "Loop detection"]
tags: [ai/production]
---

# 33 · Production Gotchas

Long-running agents can look active while burning budget, leaking internal state or overloading shared infrastructure. Define hard exit conditions, isolation boundaries and verification checks before launch.

![A calendar can change mid-run](diagrams/33-production-gotchas-concept.png)

> [!question]- Why can the second request for Tuesday fail when the first succeeds?
> The first booking consumed the slot. Recheck the live calendar before every commit and stop if the same proposal keeps returning unchanged.

[Visual review](../Visual-Review.md#Chapter%2033%20%C2%B7%20Production%20Gotchas) · [Worked example](../Python.md#33-05)

## Topics and examples

> [!example]- Six examples at a glance
> ![Production · six failure tests](diagrams/33-production-gotchas-examples.png)
>
> **Open code** · [01](../Python.md#33-01) · [02](../Python.md#33-02) · [03](../Python.md#33-03) · [04](../Python.md#33-04) · [05](../Python.md#33-05) · [06](../Python.md#33-06)

1. [Reject superseded memories before acting](../Python.md#33-01) · [stale_state.py](stale_state.py)
2. [Stop repeated actions without progress](../Python.md#33-02) · [loop_detection.py](loop_detection.py)
3. [Preserve original constraints after summarization](../Python.md#33-03) · [goal_drift.py](goal_drift.py)
4. [Limit cascading worker and database demand](../Python.md#33-04) · [resource_budget.py](resource_budget.py)
5. [Recheck bookings and enforce negotiation limits](../Python.md#33-05) · [exit_conditions.py](exit_conditions.py)
6. **[Stop stalled LangGraph workers before recursion limits](../Python.md#33-06)** · [loop_guard.py](loop_guard.py)

Compare a repeated-query exit with a graph that reaches `recursion_limit`. [All examples](../Python.md#ch33)

## Revision notes

### Four production failure scenarios

| Scenario | Failure modes | Mitigations |
|---|---|---|
| **Long conversations** | Context bloat, lost-in-the-middle, context poisoning from bad tool errors, instruction drift, lossy over-summarization | Isolate subagents, cap turns/tokens/cost, trim consumed tool outputs, checkpoint-rewind past bad calls |
| **Negotiation agent** | Opens weak (15% immediately), sycophancy or emotional pressure, false promises (says 20% over 15% cap), leaks customer tiers/strategy, rude tone | Walkaway criteria, max negotiation turns, hard cap sanity check, separate **what to say vs what to commit** |
| **Retry loops & swarms** | Postgres connection pool exhaustion, lock contention, Langfuse telemetry bloat, agent traffic starving users | Cap retries, global concurrency limit, separate DB pools/read replicas/RBAC roles, tag SQL with `/* agent_id=... */` |
| **Meeting scheduler** | Infinite ping-pong, stale calendar double-booking, leaking meeting titles/attendees ("interview with X"), slot-spamming | Ask hard constraints once, offer 3–4 slots/turn, expose **busy/free only** at retrieval, live recheck before booking, rate limit |

### Worked example

In [exit_conditions.py](exit_conditions.py), the scheduler sees only availability, stops repeated proposals and rechecks before booking. A draft promising 20% exceeds the 15% cap. Negotiations stop after three turns. A separate agent pool tags queries and cuts off a runaway worker without starving users.

When the [portfolio build](../27-skills/Portfolio.md) stalls, inspect errors and blocked dependencies. Recheck stale state before resuming.

## Interview questions

**How do you stop a meeting agent from leaking private calendar details?**  
Filter titles, descriptions and attendees at the retrieval/tool layer so the model only ever receives `busy`/`free` slots.

**Why separate what a negotiation agent says from what it commits?**  
Even if tool code blocks a 20% discount, a false promise in chat creates legal/PR liability and customer backlash.

**How do you detect a loop when the wording keeps changing?**  
Hash normalized actions, tool arguments and environment revisions rather than comparing free-text replies.

## Quick revision

- Rewind or trim poisoned tool errors; remember summarization is lossy.
- Enforce walkaway criteria and say-vs-commit caps on negotiators.
- Isolate agent DB pools, RBAC roles and `agent_id` SQL tags.
- Expose only `busy`/`free` slots and recheck availability before booking.

**Related** · [Context Engineering](../16-context/README.md) · [Reliability and Fault Tolerance](../30-reliability/README.md)

---

[← Previous](../32-observability/README.md) · [Home](../README.md) · [Quick review](../Review.md)
