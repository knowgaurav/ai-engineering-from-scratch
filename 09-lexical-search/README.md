---
aliases: ["09 · Lexical Retrieval", "BM25"]
tags: [ai/retrieval]
---

# 09 · Lexical Retrieval

Lexical search is useful for identifiers like `AuditEventType.PERMISSION_DENIED`. An **inverted index** maps each term to a posting list of documents and counts. A hash lookup locates the list quickly. Scoring still requires reading the matching postings.

![Why repetitions lose value](diagrams/09-lexical-search-concept.png)

> [!question]- At average document length, does tripling the term count triple its BM25 contribution?
> No. With k1 = 1.5 the multiplier rises from 1 to about 1.67. Document frequency determines the separate IDF factor.

[Visual review](../Visual-Review.md#Chapter%2009%20%C2%B7%20Lexical%20Retrieval) · [Worked example](../Python.md#09-03)

## Topics and examples

> [!example]- Six examples at a glance
> ![Lexical search · six signals](diagrams/09-lexical-search-examples.png)
>
> **Open code** · [01](../Python.md#09-01) · [02](../Python.md#09-02) · [03](../Python.md#09-03) · [04](../Python.md#09-04) · [05](../Python.md#09-05) · [06](../Python.md#09-06)

1. [Intersect posting lists for exact identifiers](../Python.md#09-01) · [postings.py](postings.py)
2. [Contrast common and rare term weights](../Python.md#09-02) · [tf_idf.py](tf_idf.py)
3. [Trace diminishing returns from repeated matches](../Python.md#09-03) · [saturation.py](saturation.py)
4. [Isolate the BM25 length penalty](../Python.md#09-04) · [length_penalty.py](length_penalty.py)
5. [Rank source files and expose lexical misses](../Python.md#09-05) · [bm25.py](bm25.py)
6. **[Expose BM25 as a LangChain BaseRetriever](../Python.md#09-06)** · [lexical_retriever.py](lexical_retriever.py)

`BaseRetriever` wraps BM25. Compare an exact identifier with a paraphrase. [All examples](../Python.md#ch09)

## Revision notes

### From counts to BM25

Term frequency (`tf`) counts occurrences in a document; document frequency (`df`) counts documents containing the term. A basic **TF-IDF** weight multiplies the count by `ln(N/df)`. A term in every document gets zero weight. **BM25** also accounts for document length and limits the benefit of repetitions.

$$\text{score}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{\text{tf} \cdot (k_1 + 1)}{\text{tf} + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$

where $\text{IDF}(t) = \ln\!\left(1 + \frac{N - \text{df} + 0.5}{\text{df} + 0.5}\right)$. Three intuitions govern ranking:
- **TF saturation (`k1`, default 1.5):** repeated matches bring diminishing returns (at average length, 1 match gives $1\times\text{IDF}$, 3 matches give $\approx 1.67\times\text{IDF}$).
- **Word rarity (IDF):** terms in nearly every document carry almost zero weight; rare identifiers dominate.
- **Length normalization (`b`, default 0.75):** penalizes long documents so extra text cannot win by sheer length (`b=0` disables it).

### Worked example and the lexical gap

On `sample_repo/`, `postings['permission_denied']` jumps straight to `audit.py` (tf=4) and `tasks.py` (tf=1), and `BillingError PLAN_LIMIT` ranks `billing.py` first (`3.441`). Yet BM25 has no concept of meaning: querying `"generate bill"` scores `0` on `"send_invoice email invoice to customer"`, and `"sign out browser cookie"` returns zero matches on `sample_repo/` despite `AuthService.logout`.

## Interview questions

**Why does BM25 saturate term frequency?**  
Repeating a keyword ten times should not make a passage ten times more relevant; `k1` caps the gain.

**Why normalize by document length?**  
Long documents match query words incidentally; `b` scales the penalty relative to average document length.

**When does lexical retrieval beat dense search, and when does it fail?**  
It wins on exact identifiers, error codes and symbols; it fails on synonyms and paraphrases (the lexical gap).

## Quick revision

- Use an inverted index (Elasticsearch/OpenSearch) for exact token lookup alongside a vector DB.
- BM25 balances saturating TF (`k1`), term rarity (IDF) and length normalization (`b`).
- Pair BM25 with dense retrieval when users mix exact identifiers and natural-language paraphrases.

**Related** · [Chunking Strategies](../07-chunking/README.md) · [Hybrid Search and Ranking](../10-hybrid-search/README.md)

---

[← Previous](../08-vector-search/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../10-hybrid-search/README.md)
