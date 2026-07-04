"""A local calibration set. Expand with representative traffic before choosing a threshold."""

from fastembed import TextEmbedding

SEEDS = [
    "How do I install the Python package?",
    "How do I cancel an order?",
    "When will I receive my refund?",
]
# None means the query must miss even if it shares words with a cached request.
TRIALS = [
    ("How can I install the Python package?", 0),
    ("How do I uninstall the Python package?", None),
    ("Can I cancel my order?", 1),
    ("How do I cancel a refund?", None),
    ("When should I expect the refund?", 2),
    ("When will I receive my order?", None),
]


def sweep(seeds, trials):
    encoder = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", threads=2)
    vectors = list(encoder.embed(seeds + [q for q, _ in trials]))
    scores = []
    for vec, (_, label) in zip(vectors[len(seeds) :], trials):
        score, index = max(
            (float(vec @ ref), i) for i, ref in enumerate(vectors[: len(seeds)])
        )
        scores.append((score, index == label))
    print("Cutoff  Hit rate  Precision")
    for percent in range(70, 96, 2):
        hits = [ok for score, ok in scores if score >= percent / 100]
        precision = f"{sum(hits) / len(hits):.1%}" if hits else "n/a"
        print(f"{percent / 100:.2f}    {len(hits) / len(trials):.1%}     {precision}")


if __name__ == "__main__":
    sweep(SEEDS, TRIALS)
