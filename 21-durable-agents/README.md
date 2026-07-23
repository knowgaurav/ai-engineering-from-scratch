---
aliases: ["21 · Long-Running Agents", "Checkpointing"]
tags: [ai/agents]
---

# 21 · Long-Running Agents

A workflow that stops after reserving inventory must know whether to retry payment, release stock or continue to confirmation. A durable task store carries that decision across restarts.

![Crash after charging an order](diagrams/21-durable-agents-concept.png)

> [!question]- What prevents a second charge when the worker restarts?
> The ledger enforces uniqueness on order7/pay. Replaying the same operation leaves the original charge intact and lets the worker save completion.

[Visual review](../Visual-Review.md#Chapter%2021%20%C2%B7%20Long-Running%20Agents) · [Worked example](../Python.md#21-01)

## Topics and examples

> [!example]- Six examples at a glance
> ![Durable work · six checks](diagrams/21-durable-agents-examples.png)
>
> **Open code** · [01](../Python.md#21-01) · [02](../Python.md#21-02) · [03](../Python.md#21-03) · [04](../Python.md#21-04) · [05](../Python.md#21-05) · [06](../Python.md#21-06)

1. [Replay a payment using a stable operation ID](../Python.md#21-01) · [resume_order.py](resume_order.py)
2. [Validate and promote a scheduled workflow](../Python.md#21-02) · [workflow_engine.py](workflow_engine.py)
3. [Validate structured tasks before execution](../Python.md#21-03) · [plan_schema.py](plan_schema.py)
4. [Persist dependencies, approval and recovery](../Python.md#21-04) · [task_plan.py](task_plan.py)
5. [Compete for one task with two workers](../Python.md#21-05) · [claim_once.py](claim_once.py)
6. **[Restart a LangGraph workflow from SQLite](../Python.md#21-06)** · [durable_graph.py](durable_graph.py)

Reopen `SqliteSaver` and inspect `get_state(config).next`. Resume with `invoke(None, config)`. [All examples](../Python.md#ch21)

## Revision notes

### Design for recovery

Break long goals into a DAG of tasks with stable IDs, types, dependencies, status, retry count and result. Reject cycles before persisting. Run independent steps in parallel; unblock dependants only after prerequisites complete.

![Long-Running Agents · worked example](diagrams/flow.svg)

Checkpoint every transition atomically. Retry transient failures within budget, mark exhausted tasks `failed` and block dependants.

Temporal workflows replay deterministic orchestration history while activities execute external effects; attach a stable idempotency key to every side effect.

### Worked examples

1. **Payment replay.** After a crash, retry the charge with the same operation ID to recover the existing ledger entry.
2. **[Workflow engine](Workflow-engine.md).** Promote a draft through testing to scheduled execution. Persist progress in Postgres and refresh OAuth centrally.
3. **Planner and executor**. A human approves, modifies or rejects the plan before SQLite stores it. Workers receive their dependencies’ saved results. A judge compares each output with its acceptance criteria. A low score costs a retry. Restart only orphaned work.

In [task_plan.py](task_plan.py), removing deployment leaves five tasks. After recovery, an empty result triggers a retry. Two failed reviews of `task_003` block both dependants.

The [portfolio build](../27-skills/Portfolio.md) resumes the page after a crash. The stylesheet already passed, so its worker stays idle.

## Interview questions

**What belongs in a durable task checkpoint?**  
Task IDs, dependencies, status, retry counts, completed outputs and environment versions needed to resume safely.

**Why reset `in_progress` tasks on restart, and when is that unsafe?**  
With one process, anything still `in_progress` was interrupted and must rerun. With several workers it may still be running, so check a lease first.

**Why use a SQLite task store instead of only a chat checkpointer?**  
It exposes per-step status, parallel readiness, retry limits and downstream blocking directly to `/task_status` and recovery loops.

## Quick revision

- Validate DAG acyclicity and persist every state transition atomically.
- Guard external effects with idempotency keys.
- Unlock independent tasks once dependencies complete; block dependants when retries exhaust.
- Gate plans with human approval; pass prior outputs to dependants; judge results.

**Related** · [Short-Term Memory](../17-short-term-memory/README.md) · [Human-in-the-Loop](../22-human-approval/README.md) · [Multi-Agent Coordination](../24-coordination/README.md)

---

[← Previous](../20-agent-patterns/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../22-human-approval/README.md)
