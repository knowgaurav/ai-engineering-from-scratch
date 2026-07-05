"""Compare precision, recall and hit rate by K."""

from ranking_metrics import evaluate

expected = {"quota": 2, "caller": 1}
for order in [["caller", "policy", "quota"], ["quota", "caller", "policy"]]:
    for k in [1, 2, 3]:
        result = evaluate(order, expected, k)
        print(
            order[:k], {m: round(result[m], 3) for m in ["precision", "recall", "hit"]}
        )
