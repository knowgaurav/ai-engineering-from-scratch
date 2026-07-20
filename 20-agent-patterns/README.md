---
aliases: ["20 · Agentic Design Patterns", "ReAct"]
tags: [ai/agents]
---

# 20 · Agentic Design Patterns

Choose a loop by asking what the system learns after each action. A coding assistant receives test results, a research assistant receives documents and an order workflow receives status changes.

![Correct a missing monitor](diagrams/20-agent-patterns-concept.png)

> [!question]- What information makes the second attempt useful?
> The verifier compares quantities with the original order and returns the missing monitor count. The calculator then uses the trusted unit prices.

[Visual review](../Visual-Review.md#Chapter%2020%20%C2%B7%20Agentic%20Design%20Patterns) · [Worked example](../Python.md#20-01)

## Topics and examples

> [!example]- Six examples at a glance
> ![Patterns · six feedback loops](diagrams/20-agent-patterns-examples.png)
>
> **Open code** · [01](../Python.md#20-01) · [02](../Python.md#20-02) · [03](../Python.md#20-03) · [04](../Python.md#20-04) · [05](../Python.md#20-05) · [06](../Python.md#20-06)

1. [Correct a quote with external feedback](../Python.md#20-01) · [correct_quote.py](correct_quote.py)
2. [Alternate a product lookup with calculation](../Python.md#20-02) · [react_trace.py](react_trace.py)
3. [Schedule independent work before verification](../Python.md#20-03) · [plan_execute.py](plan_execute.py)
4. [Carry failed checks into a fresh iteration](../Python.md#20-04) · [bounded_restart.py](bounded_restart.py)
5. [Verify an algorithm using measured path lengths](../Python.md#20-05) · [isolation_forest.py](isolation_forest.py)
6. **[Build a LangGraph proposal and critique loop](../Python.md#20-06)** · [reflection_graph.py](reflection_graph.py)

Follow the conditional edge back to the proposal. Compare one attempt with two. [All examples](../Python.md#ch20)

## Revision notes

### Select a pattern

| Pattern | Control flow | Good fit |
|---|---|---|
| Observe–Think–Act | Inspect state, select a change, observe again | Iterative debugging |
| ReAct | Alternate decisions with tool results | Search and calculation |
| Ralph Loop | Start another bounded run using persistent files and completion checks | Long coding tasks |
| Plan-and-Execute | Decompose the goal, execute steps and replan on failure | Multi-part deliverables |
| Reflexion | Record a lesson from feedback for the next attempt | Repeated, measurable failures |

A plan sets direction. A local tool loop can handle uncertainty inside each planned step. Keep the trace focused on actions, observations and outcomes so the result can be inspected.

### Worked example

A procurement agent estimates the cost of two monitors and one keyboard. The first draft counts only one monitor. A verifier compares quantities with the original request, records the omission and recomputes the total from trusted prices. A second disagreement triggers review.

Self-correction works best when the agent has external feedback. Repeating an unchanged prompt gives no new evidence.

### Choose the next action

The purchase plan needs a laptop, two monitors, desk, chair, keyboard and mouse. Lookups can run together. Quantities and arithmetic should stay in code. Compare this with the paper implementation example, where a failed run can change the next action. The [paper-to-code walkthrough](Paper-to-code.md) follows the actual Isolation Forest example and separates a successful process exit from mathematical verification.

## Interview questions

**When should you replan?**  
When a failed prerequisite makes the remaining steps invalid.

**What holds progress across fresh runs?**  
A versioned task list, current files and verified completion markers.

**How can reflection go wrong?**  
An incorrect lesson can bias later attempts. Validate it before reuse.

## Quick revision

- Match the loop to feedback.
- Persist verified progress.
- Limit correction rounds.

**Related** · [LLM and Agent Evaluation](../15-agent-evaluation/README.md) · [Long-Running Agents](../21-durable-agents/README.md)

---

[← Previous](../19-agents/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../21-durable-agents/README.md)
