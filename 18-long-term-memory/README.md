---
aliases: ["18 · Long-Term Memory", "Memory writes"]
tags: [ai/context]
---

# 18 · Long-Term Memory

“Use Go for this script” belongs to one thread. **Long-term memory** carries verified facts, events and rules across threads by namespace and key.

![Which preference wins?](diagrams/18-long-term-memory-concept.png)

> [!question]- Does using Go for one script change the next session?
> No. The temporary instruction applies to the current task. A new thread loads the saved C++ preference for u1.

[Visual review](../Visual-Review.md#Chapter%2018%20%C2%B7%20Long-Term%20Memory) · [Worked example](../Python.md#18-01)

## Topics and examples

> [!example]- Six examples at a glance
> ![Long-term memory · six rules](diagrams/18-long-term-memory-examples.png)
>
> **Open code** · [01](../Python.md#18-01) · [02](../Python.md#18-02) · [03](../Python.md#18-03) · [04](../Python.md#18-04) · [05](../Python.md#18-05) · [06](../Python.md#18-06)

1. [Resolve additions, updates and deletions](../Python.md#18-01) · [profile.py](profile.py)
2. [Store user rules across conversations](../Python.md#18-02) · [namespaces.py](namespaces.py)
3. [Separate durable preferences from temporary instructions](../Python.md#18-03) · [fact_policy.py](fact_policy.py)
4. [Retrieve prior incidents inside an owner scope](../Python.md#18-04) · [episodic_search.py](episodic_search.py)
5. [Reject stale profile revisions](../Python.md#18-05) · [conflict.py](conflict.py)
6. **[Persist LangChain tool preferences with LangGraph stores](../Python.md#18-06)** · [rules_agent.py](rules_agent.py)

Read `ToolRuntime.context` for the user ID. Verify isolation across threads and users. [All examples](../Python.md#ch18)

## Revision notes

### Three conceptual kinds of LTM

SQL, vector, key-value and graph stores can each support all three kinds.

| Kind | Question | Example | Typical lookup |
|---|---|---|---|
| **Semantic** | What do I know? | Language preference (`C++`) | Exact `(user, "profile")` key |
| **Episodic** | What happened before? | Past pool-leak fix (`inc-42`) | Time, entity or vector search |
| **Procedural** | How should I behave? | "Always respond in bullet points" | User rules or skill name |

### Write discipline and STM + LTM assembly

“Use Go for this script” expires with the task. “I prefer C++” may update a profile. Use typed **ADD** for list entries, **UPSERT** for single values and **DELETE** for removals. “Don’t remove Sara” must leave Sara intact.

Pick storage by access pattern: **Redis** for low-latency cached profiles with TTL, **DynamoDB** partitioned by owner with a scope/attribute sort key, **SQL** for relational state, and **vector search** for episodic recall (filter by user/project first). Write verified preferences immediately or extract them after a session. Reject updates based on outdated revisions. Current-thread overrides win temporarily without mutating durable defaults.

### Worked example (`profile.py`)

[profile.py](profile.py) rejects an outdated Java preference and applies Go temporarily. Save C++ and a bullet-point rule for `u1`. Restart under `u1/t2` and check that both persist while the conversation starts empty. Switch to `u2/t1` and verify isolation.

## Interview questions

**How do `SqliteSaver` and `SqliteStore` differ?**  
`SqliteSaver` checkpoints thread-scoped STM (`thread_id`); `SqliteStore` holds cross-session LTM keyed by `(namespace, key)`.

**Why avoid vector search for exact user preferences?**  
Direct key lookup is deterministic and prevents plausible near-matches or stale preferences from surfacing.

**How do you prevent LTM corruption during updates?**  
Enforce typed schemas, per-field ADD/UPSERT/DELETE, revision guards and negation checks before deletes.

## Quick revision

- Separate STM (`thread_id`) from LTM (`user_id` namespace).
- Semantic memory stores facts, episodic memory stores events and procedural memory stores rules.
- Inject LTM explicitly into new threads; never assume automatic carryover.
- Guard writes with revisions, per-field ops and negation checks.

**Related** · [Short-Term Memory](../17-short-term-memory/README.md) · [Query and Retrieval Optimization](../12-retrieval-optimization/README.md) · [LLM Safety](../28-llm-safety/README.md)

---

[← Previous](../17-short-term-memory/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../19-agents/README.md)
