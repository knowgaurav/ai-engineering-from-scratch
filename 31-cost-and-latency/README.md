---
aliases: ["31 · Performance and Cost Optimization", "TTFT"]
tags: [ai/production]
---

# 31 · Performance and Cost Optimization

Count every retry, cache write and tool fee. Compare cost per completed task. Reserve budget before dispatch.

![When prefix caching pays off](diagrams/31-cost-and-latency-concept.png)

> [!question]- Why can caching cost more than sending every prompt fresh?
> In this example, each cache write costs more than a fresh read. Without later hits the extra write cost is never recovered.

[Visual review](../Visual-Review.md#Chapter%2031%20%C2%B7%20Performance%20and%20Cost%20Optimization) · [Worked example](../Python.md#31-05)

## Topics and examples

> [!example]- Six examples at a glance
> ![Performance · six trade-offs](diagrams/31-cost-and-latency-examples.png)
>
> **Open code** · [01](../Python.md#31-01) · [02](../Python.md#31-02) · [03](../Python.md#31-03) · [04](../Python.md#31-04) · [05](../Python.md#31-05) · [06](../Python.md#31-06)

1. [Measure how prefix placement affects reuse](../Python.md#31-01) · [prefix_order.py](prefix_order.py)
2. [Find the cache hit rate that pays for writes](../Python.md#31-02) · [break_even.py](break_even.py)
3. [Choose models by cost per successful answer](../Python.md#31-03) · [model_routing.py](model_routing.py)
4. [Measure first-token latency and partial JSON](../Python.md#31-04) · [stream.py](stream.py)
5. [Calculate token spend and enforce a budget](../Python.md#31-05) · [cost.py](cost.py)
6. **[Price LangChain token usage with cache reads](../Python.md#31-06)** · [usage_callback.py](usage_callback.py)

`UsageMetadataCallbackHandler` aggregates two simulated receipts. Price the cached tokens separately. [All examples](../Python.md#ch31)

## Revision notes

### Prefix caching vs semantic caching

- **Prefix caching** reuses attention state for shared input tokens. An explicit cache can charge for writes. An implicit cache may reuse eligible prefixes automatically. Neither guarantees a hit. Outputs still cost money.
- Put dynamic fields last. Editing an early token shortens the reusable prefix. Concurrent cold requests can arrive before the first write finishes.
- **Semantic caching** ([Chapter 12](../12-retrieval-optimization/README.md)) returns a stored *output response* for a similar query and requires permission, freshness and threshold checks.

### Measured and illustrative numbers

- **Hourly demand.** 50,000-token prompt × 100 req/hr = 5,000,000 uncached input tokens/hr; with a warm cache and 10% misses, full-price input drops to ~500,000/hr (~90% drop).

**Input costs.** Ten prompts each have 100k stable tokens and 1k fresh tokens. At illustrative rates of \$3 fresh, \$3.75 write and \$0.30 read per million, uncached input costs \$3.030. Add the first write request (\$0.378) to nine hits (9 × \$0.033). **Total = \$0.675.** Ten misses with writes cost \$3.780.

### Latency, Batch API and streaming

Route simple requests to a cheaper model if it passes the same checks. Batch offline work. Server-sent events (SSE) expose the first token sooner. Measure time to first token (TTFT) and total latency separately. Handle cancellation and partial JSON.

## Interview questions

**How do explicit and implicit prompt caching differ from semantic caching?**  
Explicit caching marks a reusable prefix. Implicit caching depends on provider matching. Both reuse computation. Semantic caching returns a previous answer.

**Where should dynamic timestamps or user profiles sit in a prompt?**  
Put changing fields after reusable instructions and tools. An early change limits how much prefix can match.

**What production risks come with SSE streaming?**  
A disconnect can leave partial JSON. Cancel work if possible and track usage before retrying.

## Quick revision

- Put stable instructions first and dynamic fields last.
- Enforce pre-call USD/token budget caps (`TokenBudget`).
- Distinguish KV prefix caching from semantic response caching.
- Measure hit rate, write cost, TTFT and completion time together.

**Related** · [Understanding LLMs](../01-llms/README.md) · [Query and Retrieval Optimization](../12-retrieval-optimization/README.md) · [Observability and Monitoring](../32-observability/README.md)

---

[← Previous](../30-reliability/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../32-observability/README.md)
