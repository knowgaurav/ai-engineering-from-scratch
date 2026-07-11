---
aliases: ["13 · Retrieval Evaluation", "NDCG"]
tags: [ai/evaluation]
---

# 13 · Retrieval Evaluation

Start with a **golden dataset** of realistic queries, relevant IDs and verified answers for a fixed corpus. Include facts, procedures, comparisons, summaries, cross-file questions and unanswerable queries. Curate examples from logs and review synthetic drafts. Evaluate retrieval before generation.

![Move the retrieval cutoff](diagrams/13-retrieval-metrics-concept.png)

> [!question]- What changes when you include the third passage?
> You recover quota. Recall reaches 2/2, precision rises to 2/3, and the first relevant result stays at rank one.

[Visual review](../Visual-Review.md#Chapter%2013%20%C2%B7%20Retrieval%20Evaluation) · [Worked example](../Python.md#13-02)

## Topics and examples

> [!example]- Six examples at a glance
> ![Retrieval · six measurements](diagrams/13-retrieval-metrics-examples.png)
>
> **Open code** · [01](../Python.md#13-01) · [02](../Python.md#13-02) · [03](../Python.md#13-03) · [04](../Python.md#13-04) · [05](../Python.md#13-05) · [06](../Python.md#13-06)

1. [Audit gold labels against current code spans](../Python.md#13-01) · [gold_labels.py](gold_labels.py)
2. [Compare precision, recall and hit rate by K](../Python.md#13-02) · [cutoff.py](cutoff.py)
3. [Distinguish first hit from graded relevance](../Python.md#13-03) · [rank_quality.py](rank_quality.py)
4. [Sweep retrieval depth on a golden dataset](../Python.md#13-04) · [ranking_metrics.py](ranking_metrics.py)
5. [Trace missing callees in multi-file questions](../Python.md#13-05) · [missed_evidence.py](missed_evidence.py)
6. **[Evaluate a LangChain retriever in batches](../Python.md#13-06)** · [retrieval_batch.py](retrieval_batch.py)

`batch` preserves input order. Check which files disappear at `k=1`. [All examples](../Python.md#ch13)

## Revision notes

### Deterministic retrieval metrics (no LLM needed)

| Metric | Formula / meaning | Trade-off |
|---|---|---|
| **Precision@K** | `hits / K` in top-K slots. | Controls noise, latency and token cost. |
| **Recall@K** | `hits / total_relevant`. | Controls completeness; a larger `K` can improve recall at a cost in precision. |
| **Hit Rate@K** | `1` if any relevant item hits top-K, else `0`. | Binary; hides missing multi-chunk evidence. |
| **MRR** | Mean reciprocal rank, `1 / first_hit_rank` (`0` on miss). | Rewards ranking the first hit early. |
| **NDCG@K** | Gain `2^grade − 1` over `log₂(rank + 1)` divided by ideal DCG. | Scores graded rank order. |

### Local measurement on `sample_repo/` (MiniLM dense, 22 AST chunks)

| K | Prec@K | Rec@K | Hit@K | MRR | NDCG@K |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.000 | 0.521 | 1.000 | 1.000 | 1.000 |
| 3 | 0.417 | 0.604 | 1.000 | 1.000 | 0.753 |
| 5 | 0.300 | 0.688 | 1.000 | 1.000 | 0.796 |

Hit Rate and MRR stay at `1.000`. Yet `TaskService.create_task` at rank 1 leaves `recall@3 = 0.25`. Sibling methods displace callees in `auth.py`, `billing.py` and `audit.py`. Report SAML separately as an abstention (`0.232 < 0.45`).

## Interview questions

**Eval metrics look great, yet production RAG fails—what do you do?**  
Label low-rated production queries and add them to the release evaluation set.

**Why can `Hit@K` and `MRR` be 1.0 while answers miss facts?**  
Both saturate after one hit at rank 1; multi-chunk queries require `Recall@K` and per-query miss analysis.

**How do you evaluate empty ground truth?**  
Report abstention separately with a similarity threshold—recall has a zero denominator.

## Quick revision

- Pair golden queries with relevant IDs and reference answers; feed production failures back in.
- All five retrieval metrics are deterministic math—no LLM judge needed.
- Raising `K` trades Precision@K for Recall@K; inspect `recall < 1.0` misses individually.
- Report unanswerable queries as abstention, never inside Recall@K.

**Related** · [Hybrid Search and Ranking](../10-hybrid-search/README.md) · [RAG Evaluation](../14-rag-evaluation/README.md)

---

[← Previous](../12-retrieval-optimization/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../14-rag-evaluation/README.md)
