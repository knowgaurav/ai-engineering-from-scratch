"""Distinguish first hit from graded relevance."""

from ranking_metrics import evaluate
from statistics import mean

labels = {"implementation": 3, "reference": 1}
scores = []
for ranking in [
    ["reference", "implementation"],
    ["implementation", "reference"],
    ["unrelated", "reference"],
    ["unknown"],
]:
    metrics = evaluate(ranking, labels, 2)
    scores.append(metrics["rr"])
    print(ranking, "RR", metrics["rr"], "NDCG", round(metrics["ndcg"], 3))
print("Mean reciprocal rank", mean(scores))
