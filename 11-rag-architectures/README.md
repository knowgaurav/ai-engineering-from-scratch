---
aliases: ["11 · Advanced RAG Architectures", "GraphRAG"]
tags: [ai/retrieval]
---

# 11 · Advanced RAG Architectures

Start with naive RAG—one retrieval followed by generation. Add complexity only when a specific layer fails; production systems often combine layers (e.g., Hybrid retrieval under Agentic orchestration).

![Choose a retrieval path](diagrams/11-rag-architectures-concept.png)

> [!question]- Which path can find callers but miss what a function actually does?
> A call graph captures relationships. Retrieve the source body as well when the question asks about behavior.

[Visual review](../Visual-Review.md#Chapter%2011%20%C2%B7%20Advanced%20RAG%20Architectures) · [Worked example](../Python.md#11-05)

## Topics and examples

> [!example]- Six examples at a glance
> ![Retrieval · six architectures](diagrams/11-rag-architectures-examples.png)
>
> **Open code** · [01](../Python.md#11-01) · [02](../Python.md#11-02) · [03](../Python.md#11-03) · [04](../Python.md#11-04) · [05](../Python.md#11-05) · [06](../Python.md#11-06)

1. [Follow call chains across files](../Python.md#11-01) · [graph_lookup.py](graph_lookup.py)
2. [Compare RAPTOR with vectorless tree navigation](../Python.md#11-02) · [tree_rag.py](tree_rag.py)
3. [Route exact aggregation to read-only SQL](../Python.md#11-03) · [structured_query.py](structured_query.py)
4. [Correct stale retrieval with a bounded fallback](../Python.md#11-04) · [corrective.py](corrective.py)
5. [Route definitions and impact questions differently](../Python.md#11-05) · [adaptive.py](adaptive.py)
6. **[Retry weak retrieval with LangGraph conditional edges](../Python.md#11-06)** · [corrective_graph.py](corrective_graph.py)

Try an identifier, a paraphrase and an unrelated question. Inspect all three graph routes. [All examples](../Python.md#ch11)

## Revision notes

### Five-layer RAG decision map

| Layer | Choose this pattern when… |
|---|---|
| **Retrieval** | **Hybrid** for mixed lookups; **GraphRAG** (NetworkX/Neo4j) for a knowledge graph of calls and imports; **SQL/Web** for structured or live data; **RAPTOR** or **Vectorless PageIndex** for hierarchical corpora. |
| **Improvement** | Query rewriting, decomposition, HyDE, or **Fusion RAG** (multiple queries merged via RRF). |
| **Reasoning** | **Multi-hop RAG** when answering chains facts across documents. |
| **Validation** | **CRAG** (external grader + web fallback) for stale corpora; **Self-RAG** for in-generator critique. |
| **Orchestration** | **Adaptive RAG** routes by difficulty; **Agentic RAG** runs a bounded LLM planner ([Chapter 19](../19-agents/README.md)). |

### Key architectural trade-offs

- **Hybrid** runs both channels. A model router can save retrieval work when the avoided search costs more than routing.
- **GraphRAG vs AST/Hybrid:** In the [sample comparison](../14-rag-evaluation/README.md), GraphRAG (`depth=2`) beat Hybrid on call chains (`1.0` vs `0.286` recall) and answered module-import queries AST missed, yet scored `0.000` on behavior questions (`0.389` prec, `0.340` rec). Pair edges with snippets or Hybrid search.
- **RAPTOR** embeds leaves and clustered summaries at multiple levels. **PageIndex** navigates a document outline without vectors. It can follow cross-references but may require several model calls.

## Interview questions

**How do RAPTOR and Vectorless PageIndex differ?**  
RAPTOR embeds leaves and parent summaries into one vector DB; PageIndex skips vectors and lets an LLM reason down a Table-of-Contents tree.

**Why did GraphRAG win call chains yet score low overall?**  
Typed edges (`CALLS`, `IMPORTS`, `RAISES`) capture structure but omit constant values and branch behavior without attached snippets.

**How does Fusion RAG differ from Hybrid Retrieval?**  
Hybrid combines retrievers on one query; Fusion combines multiple rewritten queries via RRF.

## Quick revision

- Map variants to retrieval, improvement, reasoning, validation, or orchestration.
- Prefer static Hybrid over Agentic routing when both channels are routinely needed.
- Pair GraphRAG edges with snippets; pick RAPTOR for multi-level vector search or PageIndex for ToC tree reasoning.
- Cap agentic/corrective loops with explicit call limits.

**Related** · [Hybrid Search and Ranking](../10-hybrid-search/README.md) · [Query and Retrieval Optimization](../12-retrieval-optimization/README.md) · [RAG Evaluation](../14-rag-evaluation/README.md)

---

[← Previous](../10-hybrid-search/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../12-retrieval-optimization/README.md)
