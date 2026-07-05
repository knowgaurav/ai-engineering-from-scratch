"""Trace missing callees in multi-file questions."""

from ranking_metrics import (
    GOLDEN_SET,
    load_ast_repo,
    dense_rank,
    TextEmbedding,
    MODEL_NAME,
)

case = max(GOLDEN_SET, key=lambda c: len(c.truth))
chunks = load_ast_repo()
model = TextEmbedding(MODEL_NAME, threads=2)
ranking = [
    name
    for _, name in dense_rank(
        model, case.query, chunks, list(model.embed([c["text"] for c in chunks]))
    )
]
print(case.query)
for name in case.truth:
    position = ranking.index(name) + 1 if name in ranking else None
    print(name, "rank", position, "kept" if name in ranking[:3] else "missing at K=3")
