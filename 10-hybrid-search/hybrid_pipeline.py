"""Local hybrid search: financial metadata filter + cross-encoder, and sample_repo/ RRF."""

import sys
from pathlib import Path

from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "07-chunking"))
sys.path.insert(0, str(ROOT / "09-lexical-search"))

from bm25 import rank
from chunk_code import load_ast_repo
from fusion import rrf

FINANCE_DOCS = {
    "A": (2025, 4, "Financial summary. Total revenue reached $12M."),
    "B": (2026, 1, "Financial summary. Total revenue reached $15M."),
    "C": (2025, 1, "Financial summary. Total revenue reached $10M."),
    "D": (
        2026,
        1,
        "Revenue targets were revised. This document contains no actual sales figures.",
    ),
    "E": (2026, 1, "Operating expenses totalled $7M."),
}


def find_financial(question: str, encoder: TextEmbedding, reranker: TextCrossEncoder, period=None):
    docs = {
        key: text
        for key, (year, q, text) in FINANCE_DOCS.items()
        if period is None or period == (year, q)
    }
    if not docs:
        return []
    query, *vectors = encoder.embed([question, *docs.values()])
    dense = {key: float(query @ vector) for key, vector in zip(docs, vectors)}
    sparse = dict(rank(question, docs))
    pool = [key for key, _ in rrf(dense, sparse)[:40]]
    scores = reranker.rerank(question, [docs[key] for key in pool])
    results = sorted(zip(pool, map(float, scores)), key=lambda item: -item[1])
    print("  Dense   :", sorted(dense, key=dense.get, reverse=True))
    print("  Sparse  :", list(sparse))
    print("  RRF     :", pool)
    print("  Reranked:", [(k, round(s, 3)) for k, s in results])
    return results[:5]


def run_code_hybrid(encoder: TextEmbedding, reranker: TextCrossEncoder) -> None:
    """Compare dense, lexical (BM25), RRF, and cross-encoder ranks on sample_repo/ AST chunks."""
    chunks = load_ast_repo(granularity="method")
    docs = {item["id"]: item["text"] for item in chunks}
    chunk_ids = list(docs)
    chunk_vecs = list(encoder.embed([docs[cid] for cid in chunk_ids]))

    queries = [
        ("Exact identifier", "SESSION_TTL"),
        ("Semantic paraphrase", "how long to get money back on a paid subscription"),
    ]
    for label, query in queries:
        q_vec = next(encoder.embed([query]))
        dense = {cid: float(q_vec @ vec) for cid, vec in zip(chunk_ids, chunk_vecs)}
        sparse = dict(rank(query, docs))
        fused = rrf(dense, sparse)
        pool = [cid for cid, _ in fused[:6]]
        rerank_scores = reranker.rerank(query, [docs[cid] for cid in pool])
        reranked = sorted(zip(pool, map(float, rerank_scores)), key=lambda item: -item[1])

        dense_top = [cid.split()[-1] for cid in sorted(dense, key=dense.get, reverse=True)[:3]]
        sparse_top = [cid.split()[-1] for cid, _ in list(sparse.items())[:3]]
        fused_top = [cid.split()[-1] for cid, _ in fused[:3]]
        rerank_top = [(cid.split()[-1], round(score, 2)) for cid, score in reranked[:3]]
        print(f"\n  [{label}] {query!r}")
        print(f"    Dense top-3   : {dense_top}")
        print(f"    Lexical top-3 : {sparse_top or ['<no exact token match>']}")
        print(f"    RRF top-3     : {fused_top}")
        print(f"    Reranked top-3: {rerank_top}")


if __name__ == "__main__":
    encoder = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", threads=2)
    reranker = TextCrossEncoder("Xenova/ms-marco-MiniLM-L-6-v2", threads=2)

    print("=== 1. Financial metadata filter + RRF + Cross-Encoder ===")
    for period in [None, (2026, 1), (2028, 1)]:
        print(f"Period {period}")
        hits = find_financial("What revenue was reported in Q1 2026?", encoder, reranker, period)
        if period is None or not hits:
            print("  -> Insufficient scoped evidence.")
        else:
            top_key, _ = hits[0]
            print(f"  -> Top grounded hit: {top_key} ({FINANCE_DOCS[top_key][-1]})")

    print("\n=== 2. Codebase 3-stage ranking on sample_repo/ AST chunks ===")
    run_code_hybrid(encoder, reranker)
