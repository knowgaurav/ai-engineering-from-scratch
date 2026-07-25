---
aliases: ["22 · Human-in-the-Loop", "HITL", "HumanInTheLoopMiddleware"]
tags: [ai/agents]
---

# 22 · Human-in-the-Loop

Human-in-the-loop (HITL) review pauses consequential actions. Show the proposed change, target and consequences.

![Approval belongs to a revision](diagrams/22-human-approval-concept.png)

> [!question]- Can an approval for revision 1 authorize a later edit?
> No. Reload the pending action by thread ID, check its revision and validate the current arguments before executing.

[Visual review](../Visual-Review.md#Chapter%2022%20%C2%B7%20Human-in-the-Loop) · [Worked example](../Python.md#22-04) · [LangGraph interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)

## Topics and examples

> [!example]- Six examples at a glance
> ![Human review · six decisions](diagrams/22-human-approval-examples.png)
>
> **Open code** · [01](../Python.md#22-01) · [02](../Python.md#22-02) · [03](../Python.md#22-03) · [04](../Python.md#22-04) · [05](../Python.md#22-05) · [06](../Python.md#22-06)

1. [Review, edit and reject tool requests](../Python.md#22-01) · [approval.py](approval.py)
2. [Resume a paused LangGraph action](../Python.md#22-02) · [graph_interrupt.py](graph_interrupt.py)
3. [Escalate high-impact actions by policy](../Python.md#22-03) · [risk_routing.py](risk_routing.py)
4. [Bind approval to the reviewed change](../Python.md#22-04) · [review_edits.py](review_edits.py)
5. [Escalate expired requests without executing](../Python.md#22-05) · [timeout.py](timeout.py)
6. **[Edit or reject LangChain tools before execution](../Python.md#22-06)** · [approval_agent.py](approval_agent.py)

`HumanInTheLoopMiddleware` pauses before a write. Only the approved or edited draft survives. [All examples](../Python.md#ch22)

## Revision notes

### Interrupt policy per tool

| Tool | Interrupt when | Allowed decisions |
|---|---|---|
| `write_file` / `update_file` | always | approve · edit · reject |
| `delete_file` | always | approve · reject |
| `run_terminal_command` | predicate matches `rm `, `drop table`, `shutdown`… | approve · edit · reject |
| `ask_user` | always | respond |
| `list_files`, reads | never | — |

### Why HITL needs a checkpointer

A dynamic interrupt returns control to the caller. Resume the same `thread_id` with `Command(resume={"decisions": [...]})`.

### Worked example

[approval.py](approval.py) scripts five tool calls. `list_files` runs immediately; `write_file` pauses and is checkpointed to SQLite. A fresh process then reviews the **same** action:

1. Edit to `../../etc/passwd` → revalidation fails; still pending, the denied edit is logged with its `sk-` key redacted.
2. Valid edit → revision 2. A late approval for revision 1 is ignored as stale.
3. Approve revision 2 → executes; `pytest -q` runs without a pause (predicate false).
4. Reject `rm -rf build` with feedback → the message becomes the tool result.
5. `edit` on `delete_file` is refused (approve/reject only).

`list_files` never runs twice, and the decision table holds zero raw secrets.

### Other approval points

Ask for missing facts at clarification points. Use calibrated signals for escalation. The workflow allows edits in `READY_TO_TEST`. [Task planning](../21-durable-agents/task_plan.py) offers approval, modification or rejection before persistence.

In the [portfolio demo](../27-skills/Portfolio.md), approval turns a proposed plan into four task rows. A later high-risk action still needs its own check.

## Interview questions

**Why does HITL require a checkpointer while guardrails don't?**  
Resumption requires persisted state. A synchronous guardrail can decide within one call.

**Why revalidate an edited action?**  
A reviewer's edit is new input. It must pass the same path, schema and policy checks, and approval binds to the new revision.

**How do you avoid approval fatigue?**  
Interrupt only on risky tools or predicates, show concrete diffs and expire or escalate stale requests—silence is never approval.

## Quick revision

- Interrupt on critical, destructive, external and payment actions.
- Configure allowed decisions per tool; use predicates for conditional gates.
- Checkpoint by `thread_id`; resume without repeating finished steps.
- Revalidate edits, bind approval to a revision, redact the audit log.

**Related** · [Long-Running Agents](../21-durable-agents/README.md) · [Agent Safety](../29-agent-safety/README.md)

---

[← Previous](../21-durable-agents/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../23-multi-agent/README.md)
