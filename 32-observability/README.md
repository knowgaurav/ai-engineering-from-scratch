---
aliases: ["32 · Observability and Monitoring", "Tracing"]
tags: [ai/production]
---

# 32 · Observability and Monitoring

When spend doubles or responses slow down, trace each request to the agent iteration, prompt revision and tool retry that contributed to it.

![Why 1,400 ms of work takes 1 s](diagrams/32-observability-concept.png)

> [!question]- If the shorter check takes 100 ms less, how much sooner does this request finish?
> It finishes at the same time. The 600 ms check still determines when synthesis can start. Both checks contribute to total work.

[Visual review](../Visual-Review.md#Chapter%2032%20%C2%B7%20Observability%20and%20Monitoring) · [Worked example](../Python.md#32-02)

## Topics and examples

> [!example]- Six examples at a glance
> ![Observability · six questions](diagrams/32-observability-examples.png)
>
> **Open code** · [01](../Python.md#32-01) · [02](../Python.md#32-02) · [03](../Python.md#32-03) · [04](../Python.md#32-04) · [05](../Python.md#32-05) · [06](../Python.md#32-06)

1. [Join model and tool spans into one trace](../Python.md#32-01) · [trace_cost.py](trace_cost.py)
2. [Compare summed work with elapsed latency](../Python.md#32-02) · [critical_path.py](critical_path.py)
3. [Allocate spend by feature and model](../Python.md#32-03) · [attribution.py](attribution.py)
4. [Enforce user and feature budgets independently](../Python.md#32-04) · [spend_alerts.py](spend_alerts.py)
5. [Find an expensive prompt revision in span data](../Python.md#32-05) · [regressions.py](regressions.py)
6. **[Trace LangChain model and tool events locally](../Python.md#32-06)** · [trace_agent.py](trace_agent.py)

Pair model and tool events by run ID. Follow parent IDs without logging prompts. [All examples](../Python.md#ch32)

## Revision notes

### Nested traces and OpenTelemetry

Nest model and tool spans under the agent iteration that triggered them. Capture model ID, input and output tokens and finish reasons with **OpenTelemetry**. Export to Langfuse, LangSmith or another trace backend.

![Observability and Monitoring · worked example](diagrams/flow.svg)

Join logs by trace and span IDs. Redact before export and evaluate traces asynchronously.

### Cost attribution, alerts and HTTP 429 cut-off

Tag every LLM call on at least three dimensions (`propagate_attributes`): **`user_id`**, **`feature_name`** and **`step`** (plus tier or department). This answers which top users drive 40% of spend, which feature spiked 3× week-over-week and which agent step costs most.

Track rolling daily spend per user and spend rates by feature and step. Reserve budget before dispatch. Return HTTP `429` when a request would exceed the limit.

### Worked example

A trace runs retrieval (100 ms), two parallel checks (400 ms and 600 ms) and synthesis (300 ms). End-to-end latency follows the critical path (~1,000 ms), while summed span work is 1,400 ms and billable tokens accumulate across every branch.

For the [portfolio build](../27-skills/Portfolio.md), join the project ID, task ID and provider call ID. Look for a completed brief, stalled dependants and repeated attempts. Redact sensitive fields before exporting traces. Use a local trace sink when data must stay on the host.

## Interview questions

**Why use OpenTelemetry GenAI conventions instead of a vendor SDK?**  
Standardized span attributes (`gen_ai.*`) avoid lock-in and keep dashboards consistent across providers and backends.

**Which three tags are essential for LLM cost attribution?**  
`user_id`, `feature_name` and `step`—identifying heavy users, regressing features and expensive loop steps.

**When should budget enforcement reject a request?**  
Before calling the model, returning HTTP `429` so runaway loops stop spending immediately.

## Quick revision

- Nest spans: request → iteration → LLM → tool.
- Use OTel `gen_ai.*` attributes to avoid vendor lock-in.
- Attribute every call by `user_id`, `feature_name` and `step`.
- Enforce budgets pre-call with HTTP `429` and export JSONL for evals.

**Related** · [LLM and Agent Evaluation](../15-agent-evaluation/README.md) · [Reliability and Fault Tolerance](../30-reliability/README.md) · [Performance and Cost Optimization](../31-cost-and-latency/README.md)

---

[← Previous](../31-cost-and-latency/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../33-production-gotchas/README.md)
