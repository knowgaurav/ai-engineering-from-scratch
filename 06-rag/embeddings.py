"""Compare identifier and paraphrase similarities."""

from fastembed import TextEmbedding
from retrieve import MODEL_NAME, REPO, index_repo

model = TextEmbedding(MODEL_NAME, threads=2)
chunks = index_repo(REPO, 512)
vectors = list(model.embed([c.text for c in chunks]))
for q in [
    "refund_window_days",
    "How long can I get my money back?",
    "How do I sign out?",
]:
    query = next(model.embed([q]))
    ranked = sorted(
        zip(vectors, chunks), key=lambda pair: float(query @ pair[0]), reverse=True
    )
    print(q, "dimensions:", len(query))
    for vector, part in ranked[:2]:
        print(round(float(query @ vector), 3), part.path, part.start_line)
