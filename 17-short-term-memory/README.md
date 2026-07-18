---
aliases: ["17 · Short-Term Memory", "SQLite threads"]
tags: [ai/context]
---

# 17 · Short-Term Memory

A stateless model only sees what the application sends. **Short-term memory (STM)** is defined by **scope**, not storage: durable SQLite, Postgres or Redis logs keyed by `thread_id` remain STM because they belong to one session.

![What survives a restart?](diagrams/17-short-term-memory-concept.png)

> [!question]- Why is the SQLite history still short-term memory?
> The lookup is scoped to one user and thread. Reopening the store restores that thread without including another conversation.

[Visual review](../Visual-Review.md#Chapter%2017%20%C2%B7%20Short-Term%20Memory) · [Worked example](../Python.md#17-01)

## Topics and examples

> [!example]- Six examples at a glance
> ![Thread memory · six tests](diagrams/17-short-term-memory-examples.png)
>
> **Open code** · [01](../Python.md#17-01) · [02](../Python.md#17-02) · [03](../Python.md#17-03) · [04](../Python.md#17-04) · [05](../Python.md#17-05) · [06](../Python.md#17-06)

1. [Compare RAM and SQLite after restart](../Python.md#17-01) · [thread_memory.py](thread_memory.py)
2. [Restore a LangGraph thread from SQLite](../Python.md#17-02) · [checkpoints.py](checkpoints.py)
3. [Keep tool calls paired with their results](../Python.md#17-03) · [sliding_window.py](sliding_window.py)
4. [Update a structured summary before eviction](../Python.md#17-04) · [rolling_summary.py](rolling_summary.py)
5. [Measure exact recall after memory compression](../Python.md#17-05) · [migration_recall.py](migration_recall.py)
6. **[Combine LangChain summaries with SQLite checkpoints](../Python.md#17-06)** · [summary_agent.py](summary_agent.py)

`SummarizationMiddleware` compresses old turns. Reopen SQLite and check the snapshot ID and deadline. [All examples](../Python.md#ch17)

## Revision notes

### Progression and compression strategies

| Strategy | Benefit | Trade-off / failure mode |
|---|---|---|
| In-memory list | Zero setup during a run | Lost on restart; grows linearly |
| SQLite checkpointer (`SqliteSaver`) | Survives restart; isolates threads | Unbounded without trimming |
| Message trimming | Drops low-signal acks (0 LLM calls) | Keeps only structural filtering |
| Sliding window | Bounded prompt budget | Evicts early decisions |
| Rolling / hierarchical summary | Compacts older turns in stages | Summaries can lose exact IDs and require an extra call |
| Semantic recall / state extraction | Fetches relevant turns or JSON state | Retrieval miss or schema maintenance |

Use `trigger=("messages", 5)` and `keep=("messages", 2)` to see compression quickly. Keep call/result pairs together. Combine recent messages, summaries, retrieved facts and structured state.

### Worked examples

In [thread_memory.py](thread_memory.py), restart drops RAM to `0` while SQLite restores `6` turns for `u1/thread-a`, isolated from other threads/users. At `limit=4`, a plain window lets `"ok"`/`"thanks!"` evict `"Python"`; trimming acks first keeps the decision and paired tool call.

In [migration_recall.py](migration_recall.py), step 1 reveals `restore_snapshot orders_07` and `4 hours`. By step 10, `sliding_window_3` (124 chars) and `rolling_lossy` (266 chars) score `0/2` exact fields, while `rolling_structured`, `hierarchical_L2`, `semantic_recall` (local MiniLM) and `production_hybrid` keep `2/2`.

## Interview questions

**Is persisted SQLite history automatically long-term memory?**  
No. Scope defines STM vs LTM; history scoped to one `thread_id` is still STM.

**What fails in rolling summarization?**  
Repeated rewrites cause summary drift that drops exact IDs and add an LLM call per cycle.

**How do you isolate and trim agent history safely?**  
Filter by `(user_id, thread_id)`, trim low-signal turns first and keep tool call/result pairs atomic.

## Quick revision

- STM vs LTM is scope (session vs cross-session), not storage medium.
- Persist threads via checkpointers; bound prompts in `before_model` hooks.
- Never split tool results from their tool calls.
- Verify exact-field recall after summarization, not just token reduction.

**Related** · [Context Engineering](../16-context/README.md) · [Long-Term Memory](../18-long-term-memory/README.md) · [Long-Running Agents](../21-durable-agents/README.md)

---

[← Previous](../16-context/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../18-long-term-memory/README.md)
