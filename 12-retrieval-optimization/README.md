---
aliases: ["12 · Query and Retrieval Optimization", "HyDE"]
tags: [ai/retrieval]
---

# 12 · Query and Retrieval Optimization

A user asks “What about returns there?” after discussing a Pune store. Searching those words loses the location—rewrite to a standalone query first while preserving identifiers, dates and exclusions.

![Split a mixed query by intent](diagrams/12-retrieval-optimization-concept.png)

> [!question]- Why keep SESSION_TTL unchanged when rewriting the question?
> It is an exact identifier. A plausible invented synonym can lose the source match. Route the descriptive clause separately.

[Visual review](../Visual-Review.md#Chapter%2012%20%C2%B7%20Query%20and%20Retrieval%20Optimization) · [Worked example](../Python.md#12-01)

## Topics and examples

> [!example]- Six examples at a glance
> ![Retrieval · six optimizations](diagrams/12-retrieval-optimization-examples.png)
>
> **Open code** · [01](../Python.md#12-01) · [02](../Python.md#12-02) · [03](../Python.md#12-03) · [04](../Python.md#12-04) · [05](../Python.md#12-05) · [06](../Python.md#12-06)

1. [Rewrite and split compound queries by intent](../Python.md#12-01) · [route_query.py](route_query.py)
2. [Use a hypothetical passage to improve retrieval](../Python.md#12-02) · [hyde.py](hyde.py)
3. [Estimate Jaccard similarity with MinHash](../Python.md#12-03) · [deduplicate.py](deduplicate.py)
4. [Enforce scope and freshness on cache hits](../Python.md#12-04) · [semantic_cache.py](semantic_cache.py)
5. [Calibrate similarity against costly false hits](../Python.md#12-05) · [cache_sweep.py](cache_sweep.py)
6. **[Route queries with LangChain RunnableBranch](../Python.md#12-06)** · [query_router.py](query_router.py)

`RunnableBranch` chooses one retriever per clause. Exact symbol misses stay visible. [All examples](../Python.md#ch12)

## Revision notes

### Query transformations and routing

- **Expansion & Decomposition:** Multi-query retrieval merges ranked hits from several phrasings. Expansion adds synonyms (*refund*, *exchange*). Decomposition splits compound queries into focused sub-queries: on `sample_repo/`, a mixed query (*"`SESSION_TTL` … and money back on a paid subscription"*) gets `recall@3 = 0.50` even with Hybrid RRF, while decomposing into two routed sub-queries reaches `1.00`.
- **Routing.** Lexical search finds `SESSION_TTL` first. Dense search wins for “money back on a paid subscription”. A model router costs one extra call. Split mixed requests before choosing a retriever.
- **HyDE:** Embeds a generated hypothetical answer as the search key; only retrieved sources count as evidence. Effective on abstract prose (*"liquid trees"* → microalgal photobioreactors), but **risky on private codebases** where hallucinated symbols (`JWT_EXPIRY_MINUTES`) pull similarity away from real files.

### Caching, deduplication and freshness

A **semantic cache** reuses answers for nearby queries, keyed by scope, policy version and entities (two stores need separate keys). Calibrate thresholds on labelled paraphrases vs near misses: one example sweep produced `27.2%` / `89.7%` precision at `0.90`, `19.2%` / `92.7%` at `0.92`, and minimal gain at `0.94`.

Use **MinHash** to estimate **Jaccard** similarity ($\frac{|A \cap B|}{|A \cup B|}$) for near-duplicate filtering before indexing, verifying borderline pairs directly. For **incremental indexing**, replace only changed source versions and use a source-to-cache reverse map for targeted invalidation.

## Interview questions

**When does HyDE hurt retrieval?**  
On private codebases where the LLM invents non-existent symbols that pull embeddings away from real code.

**Why avoid a universal cache threshold?**  
Similarity distributions and false-hit costs vary by task; calibrate on labelled near misses.

**How do you keep a cache fresh after edits?**  
Reindex only changed chunks and invalidate dependent cache entries via a reverse map.

## Quick revision

- Rewrite follow-ups with context; decompose mixed queries before routing.
- Route exact symbols to lexical, paraphrases to dense, or fuse both.
- Skip HyDE when private repo symbols cannot be guessed accurately.
- Calibrate cache cutoffs and invalidate via reverse source maps.

**Related** · [Hybrid Search and Ranking](../10-hybrid-search/README.md) · [Performance and Cost Optimization](../31-cost-and-latency/README.md)

---

[← Previous](../11-rag-architectures/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../13-retrieval-metrics/README.md)
