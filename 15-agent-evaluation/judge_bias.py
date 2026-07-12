"""Measure order sensitivity by swapping the same answers under two judge rules."""

from collections import Counter

# Each pair contains the same candidates in both presentations. IDs stay stable.
CASES = [
    ({"A": "Returns within 30 days.", "B": "Returns accepted."}, "30 days"),
    (
        {"A": "Send it back.", "B": "Return in original packaging."},
        "original packaging",
    ),
    ({"A": "Ask support.", "B": "Please contact support."}, "support"),
]


def grade(candidates, required, first_wins):
    """Two simulated judges, one choosing by position and one checking evidence."""
    if first_wins:
        return next(iter(candidates))
    hits = [key for key, answer in candidates.items() if required in answer]
    return hits[0] if len(hits) == 1 else "tie"


def evaluate(first_wins):
    outcomes = Counter()
    for pair, required in CASES:
        forward = grade(pair, required, first_wins)
        reverse = grade(dict(reversed(pair.items())), required, first_wins)
        result = forward if forward == reverse else "review"
        outcomes[result] += 1
        print(required, forward, reverse, "=>", result)
    print("Flip rate", outcomes["review"] / len(CASES), "outcomes", dict(outcomes))


if __name__ == "__main__":
    for biased in (True, False):
        print("First answer wins" if biased else "Required phrase wins")
        evaluate(biased)
