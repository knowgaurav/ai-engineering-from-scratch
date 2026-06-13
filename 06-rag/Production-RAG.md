# Design search over ten million documents

[Retrieval](README.md) · [Rank fusion](../10-hybrid-search/README.md) · [Verify atomic claims](../03-structured-output/Fact-checker.md)

**Interview requirement.** Serve 200 peak queries per second, ingest roughly 1,000 changes daily and tolerate around 15 minutes of update lag. Return cited evidence or refuse. Treat unsupported assertions as a failure to measure, even after adding safeguards.

![Search 10 million documents](diagrams/06-rag-project.png)

> [!question]- Can a reranker recover an omitted document?
> No. Check filtered candidate recall first. Reranking can only reorder the passages that reached it.

[Visual review](../Visual-Review.md#Project%2006%20%C2%B7%20Design%20search%20over%20ten%20million%20documents) · [Worked example](../Python.md#06-04)

## Check the arithmetic

Ten million 2 KB documents occupy about 20 GB before indexing. With eight passages per document and 1,536 float32 dimensions, raw vectors alone occupy 80,000,000 × 1,536 × 4 = **491.52 GB**. Add graph edges, metadata, headroom and replication separately. Three complete copies already exceed 1.47 TB.

Estimate demand from 50,000 users × 8 queries per day × 4.5 peak multiplier. Dividing by 86,400 gives **20.8 QPS**, so use 200 QPS as a separate design requirement. Confirm which assumption the interviewer wants.

![Filtered search, fusion and verification](diagrams/case.svg)

## Read path

1. Check permissions and a versioned cache. Embed the query.
2. Fetch 40 dense hits from Qdrant and 40 lexical hits from Elasticsearch in parallel. Fuse by passage ID with RRF.
3. Rerank the shortlist. One possible policy abstains when no score exceeds 0.4. Calibrate that threshold for the actual reranker.
4. Supply five passages with source spans. Refuse when the generator reports insufficient evidence.
5. Extract atomic claims and check that each follows from the cited passages. Reject unsupported claims. Entailment models can also make mistakes.

## Write path

Keep source objects in object storage and versioned document and passage records in PostgreSQL. Chunk at sentence boundaries with overlap. Build both indexes for the new revision and switch the active pointer after both succeed. Hide deleted documents immediately through a tombstone. Clean up stale index entries asynchronously.

For cached answers keep a reverse mapping from document IDs to dependent queries. A changed policy invalidates its own answers without flushing the entire cache.
