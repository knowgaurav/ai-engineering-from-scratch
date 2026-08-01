---
aliases: ["24 · Multi-Agent Coordination", "Topological sort"]
tags: [ai/multi-agent]
---

# 24 · Multi-Agent Coordination

A code review can inspect independent modules concurrently, while a summary must wait for required checks. A directed acyclic graph (DAG) captures which tasks depend on others and which can run in parallel.

![A failed parent blocks the join](diagrams/24-coordination-concept.png)

> [!question]- Can the summary start once both workers have finished running?
> Only when both succeeded. The scheduler can mark a failed task as processed while the application blocks its dependants.

[Visual review](../Visual-Review.md#Chapter%2024%20%C2%B7%20Multi-Agent%20Coordination) · [Worked example](../Python.md#24-01)

## Topics and examples

> [!example]- Six examples at a glance
> ![Coordination · six checks](diagrams/24-coordination-examples.png)
>
> **Open code** · [01](../Python.md#24-01) · [02](../Python.md#24-02) · [03](../Python.md#24-03) · [04](../Python.md#24-04) · [05](../Python.md#24-05) · [06](../Python.md#24-06)

1. [Schedule dependencies and propagate failure](../Python.md#24-01) · [schedule.py](schedule.py)
2. [Detect circular waits and report blockers](../Python.md#24-02) · [deadlock.py](deadlock.py)
3. [Deduplicate events and supersede old revisions](../Python.md#24-03) · [stale_reviews.py](stale_reviews.py)
4. [Trace a changed function to affected endpoints](../Python.md#24-04) · [api_drift.py](api_drift.py)
5. [Enforce fan-out and concurrency limits](../Python.md#24-05) · [worker_limits.py](worker_limits.py)
6. **[Join parallel LangGraph workers with Send](../Python.md#24-06)** · [review_graph.py](review_graph.py)

`Send` dispatches one job per file. The reducer combines results before the join. [All examples](../Python.md#ch24)

## Revision notes

### Schedule ready work and handle failures

Record prerequisites for every task and topologically sort them into ready batches. Keep scratch work isolated and exchange validated state through versioned records so concurrent workers cannot silently overwrite one another. When a required parent fails, mark downstream tasks `blocked` instead of running them on missing evidence.

Shipping and refunds can each wait for the other. Track `(agent, task, blocker)`. Escalate repeated handoffs without progress. Bound active workers and total tasks.

### Ordering revisions and verifying outputs

Event-driven pipelines face duplicate deliveries and concurrent updates. For pull-request reviews, deduplicate at-least-once webhooks with an idempotency key (`repo`, `pr`, `commit`) and partition queues by PR so newer commits supersede older in-flight revisions instead of posting duplicate or stale comments.

Review independent file groups in parallel. For dependent changes, check callers after their dependencies. Reject comments on unchanged lines and parse suggested fixes before posting. To update API docs, trace changed symbols to public endpoints and preserve human edits. See the [review pipeline](Code-review-pipeline.md).

In the [portfolio build](../27-skills/Portfolio.md), two workers can see the same ready row. Only the worker whose conditional update changes one row owns it. The checker waits for both HTML and CSS.

## Interview questions

**What is a synchronization barrier?**  
A join point that waits for all required parallel branches before downstream work begins.

**How do you stop stale comments when a new PR commit arrives?**  
Deduplicate webhooks by commit ID, partition work per PR and check that the commit is still the latest revision before posting.

**Why can an acyclic workflow still stall?**  
Runtime handoff cycles, worker pool starvation or unpropagated failures can block progress indefinitely.

## Quick revision

- Schedule independent subtrees in parallel; join at barriers.
- Propagate failures as `blocked` downstream tasks.
- Deduplicate events and invalidate superseded revisions.
- Verify line anchors and syntax before publishing findings.

**Related** · [Advanced Tool Calling](../05-tool-orchestration/README.md) · [Long-Running Agents](../21-durable-agents/README.md)

---

[← Previous](../23-multi-agent/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../25-mcp/README.md)
