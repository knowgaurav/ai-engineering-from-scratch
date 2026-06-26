"""Inverted index and BM25 ranking on lexical-gap fixtures and sample_repo/."""

import re
from collections import Counter, defaultdict
from math import log1p
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_REPO = ROOT / "sample_repo"
STOP_WORDS = {
    "a", "an", "the", "and", "or", "to", "in", "on", "for",
    "of", "with", "is", "are", "was", "be", "at", "by",
}


def words(text: str) -> list[str]:
    return [tok for tok in re.findall(r"[a-z0-9_]+", text.lower()) if tok not in STOP_WORDS]


def build_postings(docs: dict[str, str]) -> tuple[dict[str, dict[str, int]], dict[str, int]]:
    postings: dict[str, dict[str, int]] = defaultdict(dict)
    lengths: dict[str, int] = {}
    for key, text in docs.items():
        counts = Counter(words(text))
        lengths[key] = sum(counts.values())
        for term, tf in counts.items():
            postings[term][key] = tf
    return postings, lengths


def rank(query: str, docs: dict[str, str], k1: float = 1.5, b: float = 0.75) -> list[tuple[str, float]]:
    postings, lengths = build_postings(docs)
    n = len(docs)
    average = sum(lengths.values()) / max(n, 1)
    scores: Counter[str] = Counter()
    for term in sorted(set(words(query))):
        df = len(postings[term])
        if df == 0:
            continue
        idf = log1p((n - df + 0.5) / (df + 0.5))
        for key, tf in postings[term].items():
            norm = 1 - b + b * lengths[key] / max(average, 1e-9)
            scores[key] += idf * tf * (k1 + 1) / (tf + k1 * norm)
    return scores.most_common()


if __name__ == "__main__":
    print("=== 1. Length normalization (b=0 vs b=0.75) ===")
    length_docs = {
        "short": "invoice error",
        "long": "invoice invoice history audit summary paid order ledger record",
    }
    for b_val in (0.0, 0.75):
        print(f"  b={b_val:<4} -> {[(k, round(s, 3)) for k, s in rank('invoice', length_docs, b=b_val)]}")

    print("\n=== 2. Lexical gap demo ('create invoice' vs 'generate bill') ===")
    invoice_docs = {
        "D0": "create_invoice generate invoice for order calculate invoice total",
        "D1": "create_payment process payment validate payment method charge card",
        "D3": "send_invoice email invoice to customer attach invoice pdf",
    }
    for query in ("create invoice", "generate bill"):
        hits = [(k, round(s, 3)) for k, s in rank(query, invoice_docs)]
        print(f"  query={query!r:<18} -> {hits} (D3 missing on 'generate bill')")

    print("\n=== 3. Exact code identifiers vs paraphrase on sample_repo/ ===")
    repo_docs = {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted(SAMPLE_REPO.glob("*.py"))
    }
    postings, _ = build_postings(repo_docs)
    for term in ("permission_denied", "billingerror"):
        print(f"  postings[{term!r}] = {postings[term]}")
    for query in ("AuditEventType PERMISSION_DENIED", "BillingError PLAN_LIMIT", "sign out browser cookie"):
        hits = [(k, round(s, 3)) for k, s in rank(query, repo_docs)]
        print(f"  query={query!r:<34} -> {hits or '<no lexical match>'}")
