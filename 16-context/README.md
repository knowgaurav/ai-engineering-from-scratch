---
aliases: ["16 · Context Engineering", "Context budget"]
tags: [ai/context]
---

# 16 · Context Engineering

Each model call has a finite token budget. Reserve output space first. Divide the rest among system instructions, conversation history, retrieved evidence and tool outputs, and the current query.

![Pack a 3,300-token window](diagrams/16-context-concept.png)

> [!question]- Can the full 1,200-token log fit alongside both functions?
> No. After reserving 2,000 tokens and packing 1,070 for code, only 230 remain. A 140-token summary leaves 90 tokens free.

[Visual review](../Visual-Review.md#Chapter%2016%20%C2%B7%20Context%20Engineering) · [Worked example](../Python.md#16-05)

## Topics and examples

> [!example]- Six examples at a glance
> ![Context · six budget decisions](diagrams/16-context-examples.png)
>
> **Open code** · [01](../Python.md#16-01) · [02](../Python.md#16-02) · [03](../Python.md#16-03) · [04](../Python.md#16-04) · [05](../Python.md#16-05) · [06](../Python.md#16-06)

1. [Reserve response space before retrieval](../Python.md#16-01) · [zones.py](zones.py)
2. [Move a critical fact without changing the budget](../Python.md#16-02) · [position_sweep.py](position_sweep.py)
3. [Load only the requested function from disk](../Python.md#16-03) · [file_context.py](file_context.py)
4. [Remove duplicates and stale context before packing](../Python.md#16-04) · [prune.py](prune.py)
5. [Assemble an ordered prompt under a hard limit](../Python.md#16-05) · [pack_context.py](pack_context.py)
6. **[Trim LangChain history with before_model](../Python.md#16-06)** · [context_hook.py](context_hook.py)

`@before_model` trims whole turns. A tool call stays beside its result. [All examples](../Python.md#ch16)

## Revision notes

### Lost in the Middle: Primacy vs Recency

Lost in the middle describes a position effect on answer quality. To check it, move a critical fact while holding the question and passages constant.
- **Primacy** means the model uses evidence near the beginning more reliably.
- **Recency** favors evidence close to the final question.
- **Middle gap** means the model may miss the same fact when it appears halfway through.

### Context patterns and 5-stage pipeline

Move from fixed prompts to a dynamic context budget in five stages.

1. **Expand** — Pull memory, retrieval chunks, helper code, or tool outputs (filesystem reads fetch small excerpts on demand).
2. **Select** — Rank candidates by relevance, scope and freshness with file paths and line spans.
3. **Compress** — Summarize verbose logs or turns while keeping exact IDs, constraints, decisions and owners (verify exact-field recall, not just token savings).
4. **Prune** — Drop cross-retriever duplicates, stale outputs and irrelevant history.
5. **Order** — Place System Prompt first (**primacy**), then Memory, top Evidence, compressed Tool Results, and Current Query last (**recency**).

![Context Engineering · worked example](diagrams/flow.svg)

### Tight vs roomier budget (`pack_context.py`)

Reserve 2,000 tokens for output, instructions, memory and query. In a 3,300-token window, remove stale and duplicate evidence. Keep `create_task` (650) and `charge_seat` (420). Compress a 1,200-token log to 140 while preserving `idx_orders_created_at` and its owner. At 5,000 tokens, the log and `AuditLog.record` both fit.

## Interview questions

**Why can more context reduce quality?**  
Distractors compete with evidence, and **Lost in the Middle** weakens recall between start (primacy) and end (recency).

**How does pruning differ from compression?**  
Pruning deletes redundant or stale items; compression summarizes verbose items while preserving exact constraints, IDs and decisions.

**What does filesystem-as-context buy you?**  
Inspecting a tree first and loading small excerpts on demand avoids stuffing whole repos into every turn.

## Quick revision

- Reserve output tokens and fixed zones before dynamic evidence.
- Put instructions first (primacy) and current query last (recency).
- Run Expand → Select → Compress → Prune → Order.
- Check exact-field recall after compression, not just token reduction.

**Related** · [RAG Fundamentals](../06-rag/README.md) · [Short-Term Memory](../17-short-term-memory/README.md)

---

[← Previous](../15-agent-evaluation/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../17-short-term-memory/README.md)
