---
aliases: ["07 · Chunking Strategies", "AST"]
tags: [ai/retrieval]
---

# 07 · Chunking Strategies

A chunk should preserve the rule a reader needs while remaining small enough to rank precisely.

![Keep the method together](diagrams/07-chunking-concept.png)

> [!question]- Why include the decorator in the indexed span?
> It tells the reader how to call the method. A line split can separate that fact from the implementation.

[Visual review](../Visual-Review.md#Chapter%2007%20%C2%B7%20Chunking%20Strategies) · [Worked example](../Python.md#07-04)

## Topics and examples

> [!example]- Six examples at a glance
> ![Chunking · six boundary tests](diagrams/07-chunking-examples.png)
>
> **Open code** · [01](../Python.md#07-01) · [02](../Python.md#07-02) · [03](../Python.md#07-03) · [04](../Python.md#07-04) · [05](../Python.md#07-05) · [06](../Python.md#07-06)

1. [Measure how overlap rescues split definitions](../Python.md#07-01) · [overlap.py](overlap.py)
2. [Respect function boundaries before splitting lines](../Python.md#07-02) · [recursive.py](recursive.py)
3. [Find topic boundaries with adjacent embeddings](../Python.md#07-03) · [semantic_breaks.py](semantic_breaks.py)
4. [Extract decorated methods with the Python AST](../Python.md#07-04) · [chunk_code.py](chunk_code.py)
5. [Parse incomplete edits and recover symbol spans](../Python.md#07-05) · [syntax_tree.py](syntax_tree.py)
6. **[Trace LangChain Python chunks to source lines](../Python.md#07-06)** · [python_splitter.py](python_splitter.py)

`RecursiveCharacterTextSplitter` keeps the decorator at 128 characters but loses the method body. [All examples](../Python.md#ch07)

## Revision notes

### Tokenization vs chunking

Tokenization splits text into subwords for inference and billing. Chunking partitions documents into retrieval passages before embedding. Descriptive docstrings lift dense code retrieval by adding natural-language cues alongside syntax.

### Choose a boundary

| Method | What it preserves | Main cost |
|---|---|---|
| Fixed windows | Predictable sizes | Cuts definitions and decorators mid-block |
| Recursive splitting | Ordered separators (`class` → `def` → `\n\n` → chars) | Text-only; splits classes and drops class names |
| Semantic chunking | Related sentence groups | Extra embedding work |
| Structure-aware (AST / Tree-sitter) | Whole classes, methods, decorators and line spans | Needs a parser (`ast` for Python, Tree-sitter multi-language) |

Overlap rescues boundary logic, but duplicate chunks waste top-`k` slots.

### AST, Tree-sitter and sliding-window fallback

A 256-character recursive split cut through `AuthService` and separated `@staticmethod` from `is_within_quota` in `billing.py`. Parse complete files with `ast.parse`. Tree-sitter can also recover spans from partially edited files. Store the text and `file:start-end` for each symbol.

In the [benchmark comparison](../14-rag-evaluation/README.md), **chunk size beat embedding swaps** (hybrid retrieval at `k=4`, moving from `256 → 1500` raised precision `+0.248` and recall `+0.355` vs `<0.03` from switching embedders). AST at `k=1` beat 1,500-char text (`0.534` vs `0.366`), yet missed import-only queries (`0.000`). File discovery skips `.venv`, `__pycache__`, `.git` and `node_modules`; Tree-sitter stops at top-level blocks; and text/config or empty-AST files fall back to 50-line/10-line windows with deterministic IDs (`source::name::start_line`).

## Interview questions

**When is a whole class too large?**  
When unrelated methods dilute matches. Split by method and inject the enclosing class header.

**Does the vector DB store the AST?**  
No. AST or Tree-sitter runs at ingestion time in memory to slice syntax-complete chunks before embedding.

**Why pair Tree-sitter with a sliding-window fallback?**  
Config/Markdown files and import-only modules yield no function/class AST nodes; a line-window fallback keeps them searchable.

## Quick revision

- Fix chunking before swapping embedding models—broken fragments stay broken.
- Prefer AST/Tree-sitter boundaries with decorators, class headers, line spans and deterministic chunk IDs.
- Skip build/venv folders and fall back to sliding-window lines for non-AST or import-only files.

**Related** · [RAG Fundamentals](../06-rag/README.md) · [Lexical Retrieval](../09-lexical-search/README.md) · [Agent Skills and Harness Engineering](../27-skills/README.md)

---

[← Previous](../06-rag/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../08-vector-search/README.md)
