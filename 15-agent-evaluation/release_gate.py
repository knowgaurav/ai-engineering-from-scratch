"""Block a release on critical failures."""

from trace_eval import TICKETS, classify_v1, classify_v2


def gate(predict, min_score):
    failures = [i for i, text, u, c in TICKETS if predict(text) != (u, c)]
    critical = {i for i, _, u, _ in TICKETS if u == "HIGH"}
    accuracy = 1 - len(failures) / len(TICKETS)
    return {
        "accuracy": accuracy,
        "failed": failures,
        "release": accuracy >= min_score and critical.isdisjoint(failures),
    }


for fn in (classify_v1, classify_v2):
    print(fn.__name__, gate(fn, 0.9))
