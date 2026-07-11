---
aliases: ["14 · RAG Evaluation", "RAGAS"]
tags: [ai/evaluation]
---

# 14 · RAG Evaluation

**Context precision** scores evidence ordering. **Context recall** measures coverage. **Faithfulness** checks support. **Relevancy** checks question fit. Compare these with [ID-based metrics](../13-retrieval-metrics/README.md).

![What improved RAG recall?](diagrams/14-rag-evaluation-concept.png)

> [!question]- How much did the larger chunks help with the same encoder?
> Recall rose by 0.355 on these 18 questions. The encoder change at 256 characters moved recall by only 0.003.

[Visual review](../Visual-Review.md#Chapter%2014%20%C2%B7%20RAG%20Evaluation) · [Worked example](../Python.md#14-05)

## Topics and examples

> [!example]- Six examples at a glance
> ![RAG · six evaluation checks](diagrams/14-rag-evaluation-examples.png)
>
> **Open code** · [01](../Python.md#14-01) · [02](../Python.md#14-02) · [03](../Python.md#14-03) · [04](../Python.md#14-04) · [05](../Python.md#14-05) · [06](../Python.md#14-06)

1. [Grade passage ordering and evidence coverage](../Python.md#14-01) · [context_scores.py](context_scores.py)
2. [Separate faithfulness from answer correctness](../Python.md#14-02) · [claim_support.py](claim_support.py)
3. [Compare question fit with factual support](../Python.md#14-03) · [answer_relevance.py](answer_relevance.py)
4. [Report missing judge scores and bounds](../Python.md#14-04) · [judge_coverage.py](judge_coverage.py)
5. [Compare nine RAG configurations and local retrieval](../Python.md#14-05) · [compare_runs.py](compare_runs.py)
6. **[Separate retrieval and answer failures in LangGraph](../Python.md#14-06)** · [evidence_graph.py](evidence_graph.py)

Distinguish retrieval misses from unsupported claims. [All examples](../Python.md#ch14)

## Revision notes

### Precomputed RAGAS example (nine configurations, 18 questions)

| Config | Prec | Rec | Faith | Rel | Takeaway |
|---|---:|---:|---:|---:|---|
| Semantic 256, `k=4` | 0.333 | 0.362 | 0.603 | 0.609 | Splits code mid-body |
| Semantic 1500, `k=4` | 0.778 | 0.650 | 0.821 | 0.821 | Larger chunks lift all |
| Semantic 1500, `k=1` | 0.366 | 0.426 | 0.706 | 0.623 | Misses multi-file context |
| AST chunks, `k=1` | 0.534 | 0.600 | 0.741 | 0.682 | Beats text; skips imports |
| BM25 256, `k=4` | 0.306 | 0.242 | 0.281 | 0.449 | Wrong chunks kill faith |
| Hybrid HF 256, `k=4` | 0.667 | 0.466 | 0.649 | 0.685 | Beats either at 256 |
| Hybrid OAI 256, `k=4` | 0.641 | 0.469 | 0.686 | 0.676 | `<0.03` shift vs HF |
| **Hybrid OAI 1500, `k=4`** | **0.889** | **0.824** | **0.873** | **0.825** | Highest means, two missing judgments |
| GraphRAG `depth=2` | 0.389 | 0.340 | 0.736 | 0.394 | Wins chains; misses values |

- **Chunk size beats embeddings:** Hybrid `256→1500` gained `+0.248` prec / `+0.355` rec; HF→OpenAI at `256` moved `<0.03`.
- **Report `NaN` counts:** Hybrid 1500 excluded 2 `NaN` faithfulness rows, so `0.873` covers only 16 answers.

On `sample_repo/`, increasing `K` from 1 to 5 trades precision (`1.000→0.300`) for recall (`0.521→0.688`). Hybrid RRF improves BM25 MRR from `0.750` to `1.000`. A correct guess without supporting evidence still fails faithfulness.

## Interview questions

**Why did chunk size beat switching embeddings in Hybrid RAG?**  
Better embeddings only rank broken 256-char fragments slightly better; 1,500-char chunks supply complete code logic.

**How can an answer be factually right yet score low on faithfulness?**  
Retrieval misses the source chunk and the model guesses from memory—matching truth while bypassing context.

**Why report `NaN` counts alongside RAGAS averages?**  
Excluded `NaN` rows shrink the denominator and can inflate mean faithfulness.

## Quick revision

- Vary one knob at a time and log `NaN` judge coverage.
- Fix chunking before swapping embeddings; match retriever to query types.
- Evaluate retrieval misses and unsupported answers separately.

**Related** · [Chunking Strategies](../07-chunking/README.md) · [Advanced RAG Architectures](../11-rag-architectures/README.md) · [Retrieval Evaluation](../13-retrieval-metrics/README.md)

---

[← Previous](../13-retrieval-metrics/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../15-agent-evaluation/README.md)
