---
aliases: ["19 · Agent Fundamentals", "Agent loop", "LangChain and LangGraph"]
tags: [ai/agents]
---

# 19 · Agent Fundamentals

A workflow follows fixed steps. An agent uses observations to choose its next action. The host manages retrieval, tools, permissions, tracing and budgets.

![How an agent knows to stop](diagrams/19-agents-concept.png)

> [!question]- After locate returns billing.py, what sends the graph to END?
> The observation goes back to the model. Its next message has no pending tool calls, so tools_condition ends the graph.

[Visual review](../Visual-Review.md#Chapter%2019%20%C2%B7%20Agent%20Fundamentals) · [Worked example](../Python.md#19-06)

## Topics and examples

> [!example]- Six examples at a glance
> ![Agents · six control choices](diagrams/19-agents-examples.png)
>
> **Open code** · [01](../Python.md#19-01) · [02](../Python.md#19-02) · [03](../Python.md#19-03) · [04](../Python.md#19-04) · [05](../Python.md#19-05) · [06](../Python.md#19-06)

1. [Choose a workflow or an observation loop](../Python.md#19-01) · [decisions.py](decisions.py)
2. [Observe tool results and choose the next step](../Python.md#19-02) · [agent_loop.py](agent_loop.py)
3. [Separate model calls from tool limits](../Python.md#19-03) · [tool_budget.py](tool_budget.py)
4. [Model conditional transitions with LangGraph](../Python.md#19-04) · [graph_loop.py](graph_loop.py)
5. [Apply a bounded patch and verify the result](../Python.md#19-05) · [repair_loop.py](repair_loop.py)
6. **[Compare create_agent with an explicit LangGraph tool loop](../Python.md#19-06)** · [tool_graph.py](tool_graph.py)

Watch `tools_condition` return control to the model after lookup. [All examples](../Python.md#ch19)

## Revision notes

### Inside the tool-calling loop

LangChain’s `create_agent` manages a model and its tools. In LangGraph, `MessagesState` accumulates messages. `tools_condition` routes pending calls to `ToolNode`, which returns observations to the model. A reply without tool calls ends the loop. Use explicit edges for custom branching and recovery.

![Agent Fundamentals · worked example](diagrams/flow.svg)

### When to stop and when to retry

- **Repeated searches.** A small chunk can hide the method an agent needs. Repeating the same search adds cost without improving the evidence. Expand the retrieved span, then stop if the result stays unchanged. [Limit model and tool calls separately](../Python.md#26-05).
- **Patch verification.** A diff-based patcher must distinguish a patch that fails to apply from one that applies cleanly yet fails verification. Bind edits to file revisions, check syntax and stop on repeated identical errors.

### Worked example

`agent_loop.py` searches `sample_repo/` for `PLAN_LIMIT`: a model cap of 2 stops after two searches, a cap of 3 reads `billing.py:3` and verifies `PLAN_LIMIT = 10`, and a missing symbol hits the tool cap of 2 instead of looping. `repair_loop.py` patches an empty-input bug in a temporary workspace.

## Interview questions

**What makes an agent different from a single tool call?**  
Returned observations change subsequent tool choices and when the loop terminates.

**Who decides to retry a weak tool result, and who stops runaway retries?**  
The LLM chooses to call a tool again; the host harness enforces hard model-call, tool-call and cost caps.

**How do you decide an agent succeeded?**  
Verify grounded source evidence or a changed application state before accepting completion.

## Quick revision

- Treat the agent as LLM + harness, not a bare prompt.
- Execute tools in the host and feed observations back explicitly.
- Cap both model turns and per-tool retries outside the model.

**Related** · [Function Calling](../04-function-calling/README.md) · [Production Gotchas](../33-production-gotchas/README.md)

---

[← Previous](../18-long-term-memory/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../20-agent-patterns/README.md)
