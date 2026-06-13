---
aliases: ["05 · Advanced Tool Calling", "Parallel calls"]
tags: [ai/tools]
---

# 05 · Advanced Tool Calling

A product assistant may need both price and stock. Those reads can overlap once the product ID is known. A checkout action must wait for both and for the customer's approval.

![Retry only the missing read](diagrams/05-tool-orchestration-concept.png)

> [!question]- What should the assistant say if the second stock check times out?
> Show the known price and say availability is unknown. Keep checkout blocked until stock and approval are confirmed.

[Visual review](../Visual-Review.md#Chapter%2005%20%C2%B7%20Advanced%20Tool%20Calling) · [Worked example](../Python.md#05-02)

## Topics and examples

> [!example]- Six examples at a glance
> ![Orchestration · six decisions](diagrams/05-tool-orchestration-examples.png)
>
> **Open code** · [01](../Python.md#05-01) · [02](../Python.md#05-02) · [03](../Python.md#05-03) · [04](../Python.md#05-04) · [05](../Python.md#05-05) · [06](../Python.md#05-06)

1. [Reassemble interleaved JSON arguments by call ID](../Python.md#05-01) · [streaming.py](streaming.py)
2. [Run independent reads and retry one timeout](../Python.md#05-02) · [parallel_calls.py](parallel_calls.py)
3. [Gate checkout on complete observations](../Python.md#05-03) · [dependencies.py](dependencies.py)
4. [Detect partial failures in a multi-city answer](../Python.md#05-04) · [weather_failure.py](weather_failure.py)
5. [Bound attempts by deadline and call count](../Python.md#05-05) · [call_limits.py](call_limits.py)
6. **[Match concurrent LangGraph ToolNode results to calls](../Python.md#05-06)** · [parallel_tools.py](parallel_tools.py)

`ToolNode` returns zero seats for London and a separate error for Oslo. [All examples](../Python.md#ch05)

## Revision notes

### Design for correct selection

Name tools after specific actions and describe when to use each one. Require a product ID for an exact lookup. Let a search tool accept free text. Measure selection accuracy on labelled requests, including examples that need no call. Score argument accuracy separately.

### Orchestrate the calls

- **Streaming.** Tool names and JSON arguments can arrive in pieces. Buffer by call ID until the call completes, then parse and validate.
- **Parallel execution.** Dispatch independent reads together under a concurrency limit. Preserve their IDs and report partial failures individually.
- **Sequential execution.** Pass validated results to dependent steps. Avoid creating a shipping quote before knowing the destination.
- **Budgets.** Apply a per-call timeout, total deadline and maximum call count. Retry transient failures only when replay is safe.

### Worked example

A stock request times out while a price lookup succeeds. Repeat only the stock read. If it remains unavailable, show the price and mark availability unknown. A missing stock response is different from zero inventory.

### Partial results across cities

Two cities expose a failure a single weather lookup hides. The second tool call always returns HTTP 503. With the same user query, compare a generic instruction with one requiring each missing city to be reported. Count calls, responses and whether the final answer names the failed city. A sentence that gives only Tokyo's weather may be true but incomplete. A flight search can tolerate partial inventory, while committing a booking requires confirmation of every mandatory leg.

## Interview questions

**When does parallelism reduce latency?**  
Independent calls can finish in roughly the duration of the slowest call, plus coordination overhead.

**Why avoid retrying the entire batch?**  
Successful calls consume resources again and writes may repeat side effects.

**How do you detect a tool-selection problem?**  
Compare the requested tool to the expected one before evaluating its arguments and result.

## Quick revision

- Express dependencies.
- Keep partial successes.
- Bound attempts and elapsed time.

**Related** · [Multi-Agent Coordination](../24-coordination/README.md) · [Reliability and Fault Tolerance](../30-reliability/README.md)

---

[← Previous](../04-function-calling/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../06-rag/README.md)
