"""Select diverse passages with MMR."""

from fastembed import TextEmbedding

texts = [
    "Refunds are available for 14 days.",
    "You may request a refund within 14 days.",
    "Enterprise accounts have a 30-day refund window.",
    "New users register by email.",
]
q, *vectors = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", threads=2).embed(
    ["How long can I request a refund?"] + texts
)


def select(weight):
    chosen = []
    for _ in range(2):

        def score(i):
            redundancy = max(
                (float(vectors[i] @ vectors[j]) for j in chosen), default=0
            )
            return weight * float(q @ vectors[i]) - (1 - weight) * redundancy

        chosen.append(max((i for i in range(len(texts)) if i not in chosen), key=score))
    return [texts[i] for i in chosen]


for w in [1, 0.55]:
    print(w, select(w))
