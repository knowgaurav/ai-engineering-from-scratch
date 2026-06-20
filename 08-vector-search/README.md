---
aliases: ["08 · Vector Databases and Search", "HNSW"]
tags: [ai/retrieval]
---

# 08 · Vector Databases and Search

Store embeddings alongside IDs, source text and metadata for similarity search.

![How graph search finds a match](diagrams/08-vector-search-concept.png)

> [!question]- How would you measure what this approximate search missed?
> Use exact search on the same filtered vectors. Count how many exact top-k neighbours also appear in the approximate top k.

[Visual review](../Visual-Review.md#Chapter%2008%20%C2%B7%20Vector%20Databases%20and%20Search) · [Worked example](../Python.md#08-02)

## Topics and examples

> [!example]- Six examples at a glance
> ![Vectors · six search checks](diagrams/08-vector-search-examples.png)
>
> **Open code** · [01](../Python.md#08-01) · [02](../Python.md#08-02) · [03](../Python.md#08-03) · [04](../Python.md#08-04) · [05](../Python.md#08-05) · [06](../Python.md#08-06)

1. [Compare cosine, dot product and Euclidean distance](../Python.md#08-01) · [distances.py](distances.py)
2. [Benchmark a graph walk against exact neighbours](../Python.md#08-02) · [nearest.py](nearest.py)
3. [Estimate HNSW layers and memory overhead](../Python.md#08-03) · [index_memory.py](index_memory.py)
4. [Reopen a persistent Chroma collection](../Python.md#08-04) · [chroma_store.py](chroma_store.py)
5. [Filter Qdrant points before ranking](../Python.md#08-05) · [qdrant_filter.py](qdrant_filter.py)
6. **[Compare LangChain Chroma and Qdrant retrievers](../Python.md#08-06)** · [vector_adapters.py](vector_adapters.py)

Call `as_retriever` on both stores. Compare the file order for the same query. [All examples](../Python.md#ch08)

## Revision notes

### Similarity measures and embedding dimensions

| Measure | Meaning | Best match |
|---|---|---|
| Dot product | Sum of coordinate products | Largest |
| Cosine | Dot product divided by both vector lengths | Largest |
| Euclidean distance | Square root of summed squared differences | Smallest |

For unit vectors, squared Euclidean distance equals $2 - 2 \times \text{cosine}$, giving identical rankings. More dimensions cost storage and compute. Compare quality on the same queries. Use the same encoder and preprocessing at index and query time.

### Chroma vs Qdrant and HNSW

[Chroma](../Python.md#08-04) persists four files across a client restart. [Qdrant](../Python.md#08-05) filters candidates before scoring. A provider factory lets callers switch stores through configuration. A positive point count confirms that an index exists. Check [freshness](../27-skills/Portfolio.md) before skipping re-indexing.

Exact search compares every vector. Ten million 1,536-dimensional float32 vectors alone occupy 61.44 GB. **HNSW** samples each point’s highest layer using $l = \lfloor -\ln(U) / \ln(M) \rfloor$ for uniform $0 < U < 1$. Construction links the point to nearby candidates. Search takes long jumps on sparse upper layers, then explores a broader frontier at layer zero. Larger `M` permits more edges and costs memory. Increasing `efConstruction` spends build time. Increasing `efSearch` spends query time and can improve recall.

![Vector Databases and Search · worked example](diagrams/flow.svg)

## Interview questions

**How do you measure approximate recall?**  
Compare approximate top-`k` against exact top-`k` on the same filtered corpus (`recall@k`).

**Why choose Qdrant over Chroma for production?**  
Qdrant can fuse dense and sparse rankings in one query. The Chroma example focuses on local persistence and dense retrieval. Compare both on your workload.

**What trade-off do embedding dimensions and `efSearch` control?**  
More dimensions increase bytes per vector. A larger search frontier visits more candidates. Benchmark both on held-out queries.

## Quick revision

- Match embedding model, dimension and metric across index and query; persist indexes and guard startup against redundant re-indexing.
- Put vector-store clients behind factories so config flips Chroma ↔ Qdrant without caller edits.
- Measure approximate recall against exact results at the same latency budget.

**Related** · [RAG Fundamentals](../06-rag/README.md) · [Hybrid Search and Ranking](../10-hybrid-search/README.md) · [Agent Skills and Harness Engineering](../27-skills/README.md)

---

[← Previous](../07-chunking/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../09-lexical-search/README.md)
