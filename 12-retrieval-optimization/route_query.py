"""Compare lexical vs semantic routes, Agentic single-route vs Hybrid RRF, and HyDE caveat on sample_repo/."""

import ast
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_REPO = ROOT / "sample_repo"
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
SYMBOL_RE = re.compile(r"\b(?:[A-Z][A-Z0-9_]{2,}|[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[a-z]+_[a-z0-9_]+)\b")


@dataclass
class Chunk:
    chunk_id: str
    text: str


def load_ast_chunks(repo: Path = SAMPLE_REPO) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(repo.glob("*.py")):
        src = path.read_text(encoding="utf-8")
        lines = src.splitlines()
        tree = ast.parse(src)
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        snippet = "\n".join(lines[node.lineno - 1 : node.end_lineno])
                        chunks.append(Chunk(f"{path.name}:{target.id}", f"{path.name} {target.id}\n{snippet}"))
            elif isinstance(node, ast.ClassDef):
                for child in node.body:
                    if isinstance(child, ast.FunctionDef):
                        snippet = "\n".join(lines[child.lineno - 1 : child.end_lineno])
                        chunks.append(
                            Chunk(f"{path.name}:{node.name}.{child.name}", f"{path.name} {node.name}.{child.name}\n{snippet}")
                        )
    return chunks


STOPWORDS = {"the", "is", "are", "and", "or", "where", "what", "how", "in", "on", "of", "to", "a", "for", "from", "does", "long"}


def _terms(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text) if t.lower() not in STOPWORDS]


def bm25_rank(chunks: list[Chunk], query: str, k1: float = 1.5, b: float = 0.75) -> list[tuple[float, str]]:
    docs = [_terms(c.text) for c in chunks]
    avgdl = sum(len(d) for d in docs) / len(docs)
    df = Counter(term for doc in docs for term in set(doc))
    q_terms = _terms(query)
    scored = []
    for chunk, doc in zip(chunks, docs):
        tf = Counter(doc)
        score = 0.0
        for term in q_terms:
            if not tf[term]:
                continue
            idf = math.log((len(docs) - df[term] + 0.5) / (df[term] + 0.5) + 1.0)
            score += idf * (tf[term] * (k1 + 1)) / (tf[term] + k1 * (1 - b + b * len(doc) / avgdl))
        if score > 0:
            scored.append((score, chunk.chunk_id))
    return sorted(scored, key=lambda pair: (-pair[0], pair[1]))


def dense_rank(model: TextEmbedding, chunks: list[Chunk], doc_vecs, query: str) -> list[tuple[float, str]]:
    q_vec = next(model.embed([query]))
    scored = [(float(q_vec @ vec), c.chunk_id) for c, vec in zip(chunks, doc_vecs)]
    return sorted(scored, key=lambda pair: (-pair[0], pair[1]))


def rrf_merge(rankings: list[list[str]], k: int = 60) -> list[tuple[float, str]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(((score, cid) for cid, score in scores.items()), key=lambda pair: (-pair[0], pair[1]))


def deterministic_router(query: str) -> str:
    """Offline heuristic stand-in for an Agentic RAG router LLM (picks one retriever per query)."""
    return "lexical" if SYMBOL_RE.search(query) else "semantic"


if __name__ == "__main__":
    chunks = load_ast_chunks()
    model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", threads=2)
    doc_vecs = list(model.embed([c.text for c in chunks]))

    cases = [
        (
            "Exact symbol query",
            "Where is SESSION_TTL read from the environment?",
            {"auth.py:AuthService.from_env"},
        ),
        (
            "Conceptual paraphrase",
            "how long to get money back on a paid subscription",
            {"billing.py:BillingService.refund_window_days"},
        ),
        (
            "Mixed query (symbol + concept)",
            "Where is SESSION_TTL read and how long to get money back on a paid subscription?",
            {"auth.py:AuthService.from_env", "billing.py:BillingService.refund_window_days"},
        ),
    ]

    for label, query, expected in cases:
        lex_all = [cid for _, cid in bm25_rank(chunks, query)]
        sem_all = [cid for _, cid in dense_rank(model, chunks, doc_vecs, query)]
        lex_ids, sem_ids = lex_all[:3], sem_all[:3]
        hyb_ids = [cid for _, cid in rrf_merge([lex_all[:8], sem_all[:8]], k=60)[:3]]
        route = deterministic_router(query)
        routed_ids = lex_ids if route == "lexical" else sem_ids

        def rec(ids: list[str]) -> float:
            return len(expected & set(ids)) / len(expected)

        print(f"=== {label} ===")
        print(f"  Query   : {query}")
        print(f"  Lexical : top3={lex_ids} | top1_hit={int(bool(lex_ids[:1] and lex_ids[0] in expected))} | recall@3={rec(lex_ids):.2f} (1 retriever, 0 router LLM)")
        print(f"  Semantic: top3={sem_ids} | top1_hit={int(bool(sem_ids[:1] and sem_ids[0] in expected))} | recall@3={rec(sem_ids):.2f} (1 retriever, 0 router LLM)")
        print(f"  Routed  : picked={route:<8} -> top1_hit={int(bool(routed_ids[:1] and routed_ids[0] in expected))} | recall@3={rec(routed_ids):.2f} (1 retriever, +1 router LLM in prod)")
        print(f"  Hybrid  : top3={hyb_ids} | recall@3={rec(hyb_ids):.2f} (2 retrievers, 0 router LLM)")
        print()

    # Decompose the mixed query into two focused sub-queries and route each separately.
    sub_queries = [
        "Where is SESSION_TTL read from the environment?",
        "how long to get money back on a paid subscription",
    ]
    decomp_hits: list[str] = []
    for sq in sub_queries:
        r = deterministic_router(sq)
        top = bm25_rank(chunks, sq)[0][1] if r == "lexical" else dense_rank(model, chunks, doc_vecs, sq)[0][1]
        decomp_hits.append(top)
    mixed_expected = {"auth.py:AuthService.from_env", "billing.py:BillingService.refund_window_days"}
    print("=== Query decomposition on mixed query ===")
    print(f"  Sub-queries -> routed top-1 each: {decomp_hits} | recall={len(mixed_expected & set(decomp_hits)) / len(mixed_expected):.2f}\n")

    # HyDE on a codebase query can hallucinate nonexistent symbols.
    code_query = "Where is SESSION_TTL read from the environment?"
    hallucinated_hyde = (
        "class SettingsConfig:\n"
        "    def load_jwt_expiry(self):\n"
        "        return int(os.getenv('JWT_EXPIRY_MINUTES', '60'))\n"
    )
    direct_top = dense_rank(model, chunks, doc_vecs, code_query)[:2]
    hyde_top = dense_rank(model, chunks, doc_vecs, hallucinated_hyde)[:2]
    print("=== HyDE caveat on codebase queries ===")
    print("  Direct query top-2:", [(cid, round(s, 3)) for s, cid in direct_top])
    print("  Hallucinated HyDE :", [(cid, round(s, 3)) for s, cid in hyde_top])
    print("  -> Invented symbols (SettingsConfig/JWT_EXPIRY_MINUTES) lower similarity and miss repo-specific names.")
