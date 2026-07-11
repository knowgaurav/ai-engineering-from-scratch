"""Nine sample RAGAS configurations plus controlled local retrieval sweep on sample_repo/."""

from dataclasses import dataclass
from pathlib import Path
from statistics import mean
import sys

from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "07-chunking"))
sys.path.insert(0, str(ROOT / "09-lexical-search"))
sys.path.insert(0, str(ROOT / "10-hybrid-search"))
sys.path.insert(0, str(ROOT / "13-retrieval-metrics"))

from bm25 import rank as bm25_rank  # noqa: E402
from chunk_code import SAMPLE_REPO, load_ast_repo, windows  # noqa: E402
from fusion import rrf  # noqa: E402
from ranking_metrics import GOLDEN_SET, MODEL_NAME, dense_rank, evaluate  # noqa: E402


@dataclass(frozen=True)
class BenchmarkRun:
    name: str
    family: str
    chunk: str
    k: int
    embedding: str
    precision: float
    recall: float
    faithfulness: float
    relevancy: float
    note: str = ""


# Fixed benchmark data for comparing configurations without live judge calls.
RAGAS_BASELINES = [
    BenchmarkRun("Semantic 256 k=4", "Semantic", "256", 4, "HF", 0.333, 0.362, 0.603, 0.609),
    BenchmarkRun("Semantic 1500 k=4", "Semantic", "1500", 4, "HF", 0.778, 0.650, 0.821, 0.821),
    BenchmarkRun("Semantic 1500 k=1", "Semantic", "1500", 1, "HF", 0.366, 0.426, 0.706, 0.623),
    BenchmarkRun("AST k=1", "Semantic", "AST", 1, "HF", 0.534, 0.600, 0.741, 0.682, "misses imports"),
    BenchmarkRun("BM25 256 k=4", "Lexical", "256", 4, "none", 0.306, 0.242, 0.281, 0.449),
    BenchmarkRun("Hybrid HF 256 k=4", "Hybrid", "256", 4, "HF", 0.667, 0.466, 0.649, 0.685),
    BenchmarkRun("Hybrid OAI 256 k=4", "Hybrid", "256", 4, "OpenAI", 0.641, 0.469, 0.686, 0.676),
    BenchmarkRun(
        "Hybrid OAI 1500 k=4", "Hybrid", "1500", 4, "OpenAI", 0.889, 0.824, 0.873, 0.825, "2 NaN faith"
    ),
    BenchmarkRun("GraphRAG depth=2", "Graph", "graph", 2, "LLM-KG", 0.389, 0.340, 0.736, 0.394),
]

BY_NAME = {run.name: run for run in RAGAS_BASELINES}


def compare_baselines(before: BenchmarkRun, after: BenchmarkRun):
    changed = [
        f"{field}: {getattr(before, field)} -> {getattr(after, field)}"
        for field in ("family", "chunk", "k", "embedding")
        if getattr(before, field) != getattr(after, field)
    ]
    if len(changed) != 1:
        raise ValueError(f"Vary one parameter at a time; got {changed}")
    print(f"  {before.name} -> {after.name} ({changed[0]}):")
    deltas = [
        f"{m[:4]} {getattr(after, m) - getattr(before, m):+.3f}"
        for m in ("precision", "recall", "faithfulness", "relevancy")
    ]
    print("    " + " | ".join(deltas))


def load_window_repo(size: int = 256, overlap: int = 32) -> list[dict]:
    """Slice sample_repo/ into fixed character windows with line-range metadata."""
    chunks = []
    for path in sorted(SAMPLE_REPO.glob("*.py")):
        src = path.read_text(encoding="utf-8")
        for idx, (offset, text) in enumerate(windows(src, size=size, overlap=overlap), 1):
            start_line = src[:offset].count("\n") + 1
            end_line = start_line + text.count("\n")
            chunks.append(
                {
                    "id": f"{path.name}:win{idx}",
                    "file": path.name,
                    "start": start_line,
                    "end": end_line,
                    "text": text,
                }
            )
    return chunks


def map_window_to_ast_ids(win: dict, ast_spans: list[tuple[str, str, int, int]]) -> list[str]:
    """Return AST IDs whose file and line range overlap this character window."""
    return [
        cid
        for cid, fname, s_line, e_line in ast_spans
        if fname == win["file"] and not (win["end"] < s_line or win["start"] > e_line)
    ]


def parse_ast_spans(ast_chunks: list[dict]) -> list[tuple[str, str, int, int]]:
    spans = []
    for chunk in ast_chunks:
        loc = chunk["id"].split()[0]
        fname, line_range = loc.split(":")
        s_line, e_line = (int(x) for x in line_range.split("-"))
        spans.append((chunk["id"], fname, s_line, e_line))
    return spans


def summarize(rankings_by_query, cases, k: int) -> dict[str, float]:
    rows = [evaluate(rankings_by_query[c.query], c.truth, k) for c in cases]
    return {m: mean(r[m] for r in rows) for m in rows[0]}


def run_local_sweep():
    """Run controlled local deterministic retrieval sweeps on sample_repo/ (no LLM judge)."""
    ast_chunks = load_ast_repo()
    ast_docs = {c["id"]: c["text"] for c in ast_chunks}
    ast_spans = parse_ast_spans(ast_chunks)
    win_chunks = load_window_repo(size=256, overlap=32)

    embedder = TextEmbedding(MODEL_NAME, threads=2)
    ast_vecs = list(embedder.embed([c["text"] for c in ast_chunks]))
    win_vecs = list(embedder.embed([c["text"] for c in win_chunks]))

    cases = [c for c in GOLDEN_SET if c.truth]
    dense_ast = {c.query: [cid for _, cid in dense_rank(embedder, c.query, ast_chunks, ast_vecs)] for c in cases}
    bm25_ast = {c.query: [cid for cid, _ in bm25_rank(c.query, ast_docs)] for c in cases}
    hybrid_ast = {}
    for c in cases:
        d_scores = {cid: score for score, cid in dense_rank(embedder, c.query, ast_chunks, ast_vecs)}
        s_scores = dict(bm25_rank(c.query, ast_docs))
        hybrid_ast[c.query] = [cid for cid, _ in rrf(d_scores, s_scores, offset=60)]

    # Project top-K character windows onto overlapping AST symbol IDs (keeping rank order).
    win_by_id = {w["id"]: w for w in win_chunks}
    dense_win_k3 = {}
    for c in cases:
        top3_wins = [wid for _, wid in dense_rank(embedder, c.query, win_chunks, win_vecs)[:3]]
        mapped: list[str] = []
        for wid in top3_wins:
            hits = [cid for cid in map_window_to_ast_ids(win_by_id[wid], ast_spans) if cid in c.truth]
            mapped.append(hits[0] if hits else wid)
        dense_win_k3[c.query] = mapped

    print("\n=== Controlled Local Sweep on sample_repo/ (deterministic retrieval only; no LLM judge) ===")
    print(f"{'Experiment (1 variable changed)':<38} | {'Prec':>6} | {'Rec':>6} | {'Hit':>6} | {'MRR':>6} | {'NDCG':>6}")
    print("-" * 82)
    rows = [
        ("A1. AST Dense, K=1", summarize(dense_ast, cases, 1)),
        ("A2. AST Dense, K=3 (baseline)", summarize(dense_ast, cases, 3)),
        ("A3. AST Dense, K=5", summarize(dense_ast, cases, 5)),
        ("B1. AST BM25, K=3", summarize(bm25_ast, cases, 3)),
        ("B2. AST Hybrid (RRF k=60), K=3", summarize(hybrid_ast, cases, 3)),
        ("C1. 256-char Window Dense, K=3", summarize(dense_win_k3, cases, 3)),
    ]
    for label, stats in rows:
        print(
            f"{label:<38} | {stats['precision']:>6.3f} | {stats['recall']:>6.3f} "
            f"| {stats['hit']:>6.3f} | {stats['rr']:>6.3f} | {stats['ndcg']:>6.3f}"
        )
    print("Note: Faithfulness, Answer Relevancy, and LLM Context Prec/Rec require an LLM judge.")


def diagnose(label, expected_id, retrieved_id, context_fact, answer_fact, gold_fact):
    """Separate retrieval misses from unfaithful (unsupported) generation."""
    retrieved_hit = expected_id == retrieved_id
    faithful = answer_fact == context_fact
    factually_correct = answer_fact == gold_fact
    if retrieved_hit and faithful and factually_correct:
        verdict = "PASS: grounded and factually correct"
    elif not retrieved_hit and faithful:
        verdict = "RETRIEVAL MISS: answer is faithful to the wrong chunk (fix chunking/retrieval)"
    elif not faithful and factually_correct:
        verdict = "UNSUPPORTED ANSWER: right by LLM memory, but unfaithful to retrieved context"
    else:
        verdict = "HALLUCINATION: unsupported by context and factually wrong"
    print(f"  [{label}] hit={retrieved_hit} | faithful={faithful} | correct={factually_correct} -> {verdict}")


if __name__ == "__main__":
    print("=== RAGAS example data (18 questions, precomputed scores) ===")
    print(f"{'Config':<20} | {'Prec':>5} | {'Rec':>5} | {'Faith':>5} | {'Rel':>5} | Note")
    print("-" * 68)
    for r in RAGAS_BASELINES:
        print(f"{r.name:<20} | {r.precision:>5.3f} | {r.recall:>5.3f} | {r.faithfulness:>5.3f} | {r.relevancy:>5.3f} | {r.note}")

    print("\nSingle-variable deltas on precomputed RAGAS scores:")
    compare_baselines(BY_NAME["Semantic 256 k=4"], BY_NAME["Semantic 1500 k=4"])
    compare_baselines(BY_NAME["Semantic 1500 k=4"], BY_NAME["Semantic 1500 k=1"])
    compare_baselines(BY_NAME["Semantic 1500 k=1"], BY_NAME["AST k=1"])
    compare_baselines(BY_NAME["Hybrid HF 256 k=4"], BY_NAME["Hybrid OAI 256 k=4"])
    compare_baselines(BY_NAME["Hybrid OAI 256 k=4"], BY_NAME["Hybrid OAI 1500 k=4"])

    run_local_sweep()

    print("\n=== Retrieval-miss vs unsupported-answer diagnosis (sample_repo/ refund query: 30 days) ===")
    diagnose(
        "grounded",
        "billing.py:31-35 BillingService.refund_window_days",
        "billing.py:31-35 BillingService.refund_window_days",
        "30 days",
        "30 days",
        "30 days",
    )
    diagnose(
        "retrieval_miss",
        "billing.py:31-35 BillingService.refund_window_days",
        "billing.py:4-4 TRIAL_DAYS",
        "14 days",
        "14 days",
        "30 days",
    )
    diagnose(
        "unsupported_memory",
        "billing.py:31-35 BillingService.refund_window_days",
        "billing.py:4-4 TRIAL_DAYS",
        "14 days",
        "30 days",
        "30 days",
    )
