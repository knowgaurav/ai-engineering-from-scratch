---
aliases: ["10 · Hybrid Search and Ranking", "RRF"]
tags: [ai/retrieval]
---

# 10 · Hybrid Search and Ranking

Hybrid retrieval pairs exact identifier matches (`SESSION_TTL`) with semantic matches (“money back on a paid subscription”).

![Two rankings, one shortlist](diagrams/10-hybrid-search-concept.png)

> [!question]- Why can B outrank a first-place hit?
> B appears in both lists. Reciprocal rank fusion adds both contributions, so B beats either isolated first place.

[Visual review](../Visual-Review.md#Chapter%2010%20%C2%B7%20Hybrid%20Search%20and%20Ranking) · [Worked example](../Python.md#10-01)

## Topics and examples

> [!example]- Six examples at a glance
> ![Hybrid search · six choices](diagrams/10-hybrid-search-examples.png)
>
> **Open code** · [01](../Python.md#10-01) · [02](../Python.md#10-02) · [03](../Python.md#10-03) · [04](../Python.md#10-04) · [05](../Python.md#10-05) · [06](../Python.md#10-06)

1. [Blend normalized scores and fuse ranks](../Python.md#10-01) · [fusion.py](fusion.py)
2. [Compare filtering before and after top K](../Python.md#10-02) · [filter_order.py](filter_order.py)
3. [Select diverse passages with MMR](../Python.md#10-03) · [diversity.py](diversity.py)
4. [Measure recall lost before reranking](../Python.md#10-04) · [shortlist.py](shortlist.py)
5. [Rerank hybrid candidates with a cross-encoder](../Python.md#10-05) · [hybrid_pipeline.py](hybrid_pipeline.py)
6. **[Fuse parallel LangChain retrievers by rank](../Python.md#10-06)** · [hybrid_chain.py](hybrid_chain.py)

`RunnableParallel` executes both retrievers. Fuse file ranks after both finish. [All examples](../Python.md#ch10)

## Revision notes

A **bi-encoder** embeds queries and passages independently. A wider shortlist can increase recall. Reranking then targets precision near the top.

### Three ranking stages

| Stage | Where it runs | Typical methods |
|---|---|---|
| 1. Retrieval | Inside each index | Cosine/dot (dense), BM25/SPLADE (sparse) |
| 2. Fusion | App or DB layer (no ML; no text reread) | **RRF** $\sum \frac{1}{k+\text{rank}}$ (`k=60`), or min-max weighted $\alpha s_d + (1-\alpha) s_s$ |
| 3. Reranking | Score shortlisted pairs together | Cross-encoder reading query and passage |

Apply scope filters to every channel before fusion. Normalize weighted scores. Reciprocal Rank Fusion (RRF) uses ranks and rewards agreement. For `AuditEventType.PERMISSION_DENIED`, both local methods put `audit.py:4–9` first. Our local Qdrant query uses hand-computed BM25 weights and the engine’s RRF defaults. The separate fusion exercise uses `k=60`.

![Hybrid Search and Ranking · worked example](diagrams/flow.svg)

### Measured results

On `sample_repo/` AST chunks:
- For `'SESSION_TTL'`, lexical pins `AuthService.from_env` while dense prefers `SESSION_TTL_SECONDS`; RRF lifts `AuthService.from_env` via agreement.
- For `'how long to get money back on a paid subscription'`, dense ranks `BillingService.refund_window_days` first, lexical hits `"get"` in `AuthService`, RRF lifts the noise, and the **Cross-Encoder** rescues `refund_window_days`.

In the [benchmark comparison](../14-rag-evaluation/README.md), **Hybrid (`chunk=1500`, 0.5/0.5)** won (`0.889` prec, `0.824` rec, `0.873` faith, `0.825` rel). At 200 requests per second, reranking 40 pairs per request requires 8,000 pair scores per second.

## Interview questions

**Why can't you add raw BM25 and cosine scores directly?**  
Cosine lies in $[-1, 1]$ while BM25 is unbounded; normalize first or use rank-based RRF.

**What does RRF discard, and when does a Cross-Encoder help?**  
RRF ignores score margins and document text, so it can lift lexical noise; a Cross-Encoder scores query and text jointly on a shortlist.

**Can reranking recover a missing passage?**  
No—only if Stage 1 placed it inside the candidate pool.

## Quick revision

- Apply metadata filters to every channel before fusing by stable ID.
- Separate Stage 1 retrieval, Stage 2 fusion (RRF/weighted) and Stage 3 reranking (Cross-Encoder).
- Use Qdrant's native dense + BM25 sparse RRF behind a factory to avoid dual-DB glue.

**Related** · [Vector Databases and Search](../08-vector-search/README.md) · [Lexical Retrieval](../09-lexical-search/README.md) · [Retrieval Evaluation](../13-retrieval-metrics/README.md)

---

[← Previous](../09-lexical-search/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../11-rag-architectures/README.md)
