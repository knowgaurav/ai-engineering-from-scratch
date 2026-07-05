"""Scores are stored cosine similarities for labelled query pairs."""

PAIRS = [(0.99, True), (0.97, True), (0.94, False), (0.91, True), (0.88, False)]


def loss(threshold):
    # A wrong answer costs five times as much as a missed cache hit.
    false_hits = sum(score >= threshold and not same for score, same in PAIRS)
    misses = sum(score < threshold and same for score, same in PAIRS)
    return 5 * false_hits + misses


def reuse(record, scope, version, similarity, threshold):
    if record["scope"] != scope or record["version"] != version:
        return None
    return record["answer"] if similarity >= threshold else None


if __name__ == "__main__":
    threshold = min([0.85, 0.90, 0.95, 0.98, 1.0], key=loss)
    entry = dict(scope="Pune", version=2, answer="Returns within 30 days")
    print("Chosen threshold:", threshold)
    for version in [2, 3]:
        print(version, reuse(entry, "Pune", version, 0.98, threshold) or "Refresh")
