"""Normalize answers before majority voting."""

from collections import Counter
from prompt_trials import canonical


def vote(samples):
    counts = Counter(canonical(x, "box") for x in samples)
    answer, total = counts.most_common(1)[0]
    return answer if total > len(samples) / 2 else "no majority"


for group in [
    ["pink,red", "Red, Pink", "red"],
    ["red", "blue", "pink"],
    ["red", "red", "pink,red"],
]:
    result = vote(group)
    print(group, result, "correct", result == "pink,red")
