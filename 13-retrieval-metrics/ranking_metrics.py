"""Evaluate actual local MiniLM dense retrieval on sample_repo/ AST chunks."""

from dataclasses import dataclass
from math import log2
from pathlib import Path
from statistics import mean
import sys

from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "07-chunking"))
from chunk_code import load_ast_repo  # noqa: E402

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
ABSTAIN_THRESHOLD = 0.45


@dataclass(frozen=True)
class EvalCase:
    query: str
    kind: str
    truth: dict[str, int]
    reference: str


# Golden dataset over sample_repo/ AST chunks (relevant IDs + reference answers).
GOLDEN_SET = [
    EvalCase(
        query="What is SESSION_TTL_SECONDS and how does AuthService issue a session token?",
        kind="single_lookup",
        truth={
            "auth.py:5-5 SESSION_TTL_SECONDS": 2,
            "auth.py:36-44 AuthService.login": 2,
        },
        reference="SESSION_TTL_SECONDS is 3600; AuthService.login verifies credentials and returns a sess-<user_id> session token.",
    ),
    EvalCase(
        query="How many days does a paid plan user have to ask for money back?",
        kind="paraphrase",
        truth={"billing.py:31-35 BillingService.refund_window_days": 2},
        reference="Enterprise plans get a 30-day refund window; starter plans return TRIAL_DAYS (14 days).",
    ),
    EvalCase(
        query="What is the free plan quota limit and when does charge_seat raise BillingError?",
        kind="multi_chunk",
        truth={
            "billing.py:3-3 PLAN_LIMIT": 2,
            "billing.py:18-21 BillingService.is_within_quota": 1,
            "billing.py:23-29 BillingService.charge_seat": 2,
        },
        reference="PLAN_LIMIT is 10; charge_seat raises BillingError when seats exceed PLAN_LIMIT.",
    ),
    EvalCase(
        query="How does TaskService.create_task verify the token, check quota, and log denied access?",
        kind="cross_file",
        truth={
            "tasks.py:17-32 TaskService.create_task": 2,
            "auth.py:46-51 AuthService.get_current_user": 1,
            "billing.py:18-21 BillingService.is_within_quota": 1,
            "audit.py:18-22 AuditLog.record": 1,
        },
        reference="create_task calls get_current_user, checks is_within_quota, and records PERMISSION_DENIED via AuditLog.record on failure.",
    ),
    EvalCase(
        query="How does the service rotate SAML signing certificates?",
        kind="unanswerable",
        truth={},
        reference="Not present in sample_repo; retriever should abstain below threshold.",
    ),
]


def dcg(grades):
    return sum((2**grade - 1) / log2(rank + 1) for rank, grade in enumerate(grades, 1))


def evaluate(ranking, truth, k):
    positive = {key: grade for key, grade in truth.items() if grade > 0}
    if not positive or k < 1:
        raise ValueError("Use positive k and at least one relevant document")
    top = list(dict.fromkeys(ranking))[:k]
    grades = [positive.get(key, 0) for key in top]
    ideal = sorted(positive.values(), reverse=True)[:k]
    hits = [i for i, grade in enumerate(grades, 1) if grade]
    return dict(
        precision=len(hits) / k,
        recall=len(hits) / len(positive),
        hit=int(bool(hits)),
        rr=1 / hits[0] if hits else 0.0,
        ndcg=dcg(grades) / dcg(ideal),
    )


def dense_rank(embedder, query, chunks, vectors):
    q_vec = next(embedder.embed([query]))
    scored = [(float(q_vec @ vec), c["id"]) for c, vec in zip(chunks, vectors)]
    return sorted(scored, key=lambda item: item[0], reverse=True)


def run_eval():
    chunks = load_ast_repo()
    embedder = TextEmbedding(MODEL_NAME, threads=2)
    vectors = list(embedder.embed([c["text"] for c in chunks]))

    answerable = [case for case in GOLDEN_SET if case.truth]
    unanswerable = [case for case in GOLDEN_SET if not case.truth]
    rankings = {case.query: dense_rank(embedder, case.query, chunks, vectors) for case in GOLDEN_SET}

    print(f"Corpus: sample_repo/ ({len(chunks)} AST chunks) | Model: {MODEL_NAME}")
    print(f"{'K':>2} | {'Prec@K':>7} | {'Rec@K':>7} | {'Hit@K':>7} | {'MRR':>7} | {'NDCG@K':>7}")
    print("-" * 52)
    for k in (1, 3, 5):
        rows = [
            evaluate([cid for _, cid in rankings[case.query]], case.truth, k)
            for case in answerable
        ]
        summary = {m: mean(r[m] for r in rows) for m in rows[0]}
        print(
            f"{k:>2} | {summary['precision']:>7.3f} | {summary['recall']:>7.3f} "
            f"| {summary['hit']:>7.3f} | {summary['rr']:>7.3f} | {summary['ndcg']:>7.3f}"
        )

    print("\nFailure analysis at K=3 (queries with recall < 1.0):")
    for case in answerable:
        top3 = [cid for _, cid in rankings[case.query][:3]]
        res = evaluate(top3, case.truth, 3)
        if res["recall"] < 1.0:
            missed = [cid for cid in case.truth if cid not in top3]
            print(f"  [{case.kind}] {case.query}")
            print(f"    retrieved={top3}")
            print(f"    missed={missed} (recall@3={res['recall']:.2f}, precision@3={res['precision']:.2f})")

    print(f"\nEmpty-ground-truth abstention (threshold={ABSTAIN_THRESHOLD}):")
    for case in unanswerable:
        top_score, top_id = rankings[case.query][0]
        abstained = top_score < ABSTAIN_THRESHOLD
        print(f"  [{case.kind}] {case.query}")
        print(f"    top_score={top_score:.3f} ({top_id}) -> {'ABSTAINED' if abstained else 'FALSE HIT'}")


if __name__ == "__main__":
    run_eval()
