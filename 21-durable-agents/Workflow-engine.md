---
aliases: ["Natural-Language Workflow Engine", "Agent Studio Design"]
tags: [ai/agents, ai/production]
---

# Natural-Language Workflow Engine

Users describe recurring automations in plain English (for example, a daily Hacker News AI digest email or an abandoned-cart follow-up) and promote them from draft to scheduled runs.

![When can a schedule run?](diagrams/21-durable-agents-project.png)

> [!question]- A test succeeds. Can tomorrow’s digest run automatically?
> Only after the user approves and activates the workflow. Test mode allows edits without enabling scheduled execution.

[Visual review](../Visual-Review.md#Project%2021%20%C2%B7%20Natural-Language%20Workflow%20Engine) · [Worked example](../Python.md#21-02)

## Lifecycle and architecture

```mermaid
stateDiagram-v2
    [*] --> DRAFT
    DRAFT --> READY_TO_TEST : Decomposed & tools verified
    READY_TO_TEST --> READY_TO_TEST : User edits steps in test mode
    READY_TO_TEST --> READY_TO_RUN : User approves & activates
    READY_TO_RUN --> PAUSED : Pause schedule / trigger
    PAUSED --> READY_TO_RUN : Resume
    READY_TO_TEST --> DELETED
    READY_TO_RUN --> DELETED
    PAUSED --> DELETED
```

1. **Async decomposition (`DRAFT → READY_TO_TEST`)**: Store the prompt in `DRAFT` and emit a Kafka event. A background worker uses a capable model plus hybrid BM25/vector search over the **Tool Registry** to break the request into ordered steps, check feasibility (whether every required tool exists) and verify the plan.
2. **Test mode and approval (`READY_TO_TEST → READY_TO_RUN`)**: Users test-run the workflow and request small edits to individual steps in chat rather than regenerating the entire plan. Nothing runs on cron or event triggers until the user explicitly promotes the workflow to `READY_TO_RUN`.
3. **Centralized Connector layer (`/invoke`)**: The runtime never calls third-party APIs directly or handles raw credentials. All tool calls route through a connector proxy managing OAuth lifecycles, automatic refresh on HTTP `401`, IP whitelisting and connector health (for example, Composio, Nango or an in-house service).
4. **Per-step checkpoint/resume**: Postgres stores `workflow`, `step(id, wf_id, instructions, tools)`, `wf_execution` and `step_execution(id, wf_exec_id, step_id, messages, state)`. Each step executes an agent loop that appends to `messages` and checkpoints `(COMPLETE, messages)` on completion.

## Key trade-offs

- **Shared `messages` vs typed step contracts**: Passing the accumulated `messages` list removes rigid schema plumbing between arbitrary LLM steps, but context grows with step count. Bound it with a `max_messages` limit or pass only `last_k_messages`.
- **Compile stable paths later**: Keep agentic loops while prompts evolve, then compile frequently executed deterministic steps into fixed code tasks to cut latency and token spend.

**Code** · [workflow_engine.py](workflow_engine.py) · **Chapters** · [21 · Long-Running Agents](README.md) · [22 · Human-in-the-Loop](../22-human-approval/README.md)
