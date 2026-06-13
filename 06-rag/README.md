---
aliases: ["06 · RAG Fundamentals", "Grounding", "LangChain RAG"]
tags: [ai/retrieval]
---

# 06 · RAG Fundamentals

LLMs have static training cutoffs, no built-in state and finite context windows. Retrieval-augmented generation (RAG) supplies fresh or private evidence at query time without retraining.

![From a file to a cited answer](diagrams/06-rag-concept.png)

> [!question]- What should happen if the retriever returns only an unrelated passage?
> Abstain or try a bounded alternative search. A close vector alone cannot support a claim.

[Visual review](../Visual-Review.md#Chapter%2006%20%C2%B7%20RAG%20Fundamentals) · [Worked example](../Python.md#06-04)

## Topics and examples

> [!example]- Six examples at a glance
> ![RAG · from source to answer](diagrams/06-rag-examples.png)
>
> **Open code** · [01](../Python.md#06-01) · [02](../Python.md#06-02) · [03](../Python.md#06-03) · [04](../Python.md#06-04) · [05](../Python.md#06-05) · [06](../Python.md#06-06)

1. [Ingest source files with traceable line ranges](../Python.md#06-01) · [ingest.py](ingest.py)
2. [Compare identifier and paraphrase similarities](../Python.md#06-02) · [embeddings.py](embeddings.py)
3. [Scope evidence by year and quarter](../Python.md#06-03) · [metadata.py](metadata.py)
4. [Retrieve code and abstain below the threshold](../Python.md#06-04) · [retrieve.py](retrieve.py)
5. [Build an answer from cited policy evidence](../Python.md#06-05) · [grounded_answer.py](grounded_answer.py)
6. **[Give a LangChain agent a code retriever](../Python.md#06-06)** · [retriever_agent.py](retriever_agent.py)

`create_retriever_tool` returns text for the model and source documents for verification. [All examples](../Python.md#ch06)

## Revision notes

### Indexing and answering pipelines

**Indexing.** Split files into passages with file and line metadata. Embed them with a dedicated encoder and persist vectors alongside text. An in-memory index must be rebuilt after restart.

**Answering.** Apply scope and permission filters first, embed the query with the same encoder, retrieve top-`k` passages and instruct the model to cite file or record IDs—and abstain when evidence is absent.

![RAG Fundamentals · worked example](diagrams/flow.svg)

### Two retrieval failures

- **Missing metadata.** Three financial summaries contain \$10M, \$12M and \$15M; without time metadata the model declines to guess, while filtering `year=2026, quarter=1` isolates \$15M. See [10M-document RAG design](Production-RAG.md).
- **Incomplete code context.** A class description can answer “What does `AuthService` do?” while hiding the methods needed to list its API. Inspect retrieved line ranges before retrying the same query.

### Local worked example

On our 4-file `sample_repo/` (`k=2`, local MiniLM): `chunk_size=256` retrieves only `__init__` (imports in `tasks.py:1-7` outrank later methods), `1500` drops `get_current_user` and `logout`, and `2500` finds all six methods at 8× the retrieved characters. An unsupported Slack webhook query scores `0.19 < 0.35` and abstains.

## Interview questions

**When is RAG useful?**  
When answers require changing, private or traceable evidence outside model weights.

**Why can silent truncation be worse than a refusal?**  
A partial chunk returns a plausible but incomplete list without signalling missing definitions.

**Where do you start debugging a wrong RAG answer?**  
Inspect the exact retrieved chunks and similarity scores before tuning the generation prompt.

## Quick revision

- Keep raw text, file paths and line spans with vectors.
- Filter scope and permissions before ranking.
- Decouple the embedding model from the chat LLM, but match index and query encoders.
- Persist the vector index to avoid re-embedding on restart.

**Related** · [Chunking Strategies](../07-chunking/README.md) · [Hybrid Search and Ranking](../10-hybrid-search/README.md) · [RAG Evaluation](../14-rag-evaluation/README.md)

---

[← Previous](../05-tool-orchestration/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../07-chunking/README.md)
