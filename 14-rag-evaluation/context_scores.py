"""Grade passage ordering and evidence coverage."""

from statistics import mean

# Each passage is labelled with the reference claims it supports.
facts = {"starter": 14, "enterprise": 30}
support = {"intro": set(), "policy": {"starter"}, "exception": {"enterprise"}}


def scores(order):
    seen = set()
    precision = []
    useful = 0
    for i, name in enumerate(order, 1):
        if support[name]:
            useful += 1
            precision.append(useful / i)
        seen.update(support[name])
    return round(mean(precision), 3) if precision else 0, len(seen) / len(facts)


for order in [
    ["intro", "policy", "exception"],
    ["policy", "exception", "intro"],
    ["policy"],
]:
    print(order, "average precision and claim coverage", scores(order))
