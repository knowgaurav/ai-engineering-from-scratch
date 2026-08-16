"""Find an expensive prompt revision in span data."""

from statistics import median
from collections import defaultdict

rows = [
    ("v1", "search", 110),
    ("v1", "search", 130),
    ("v2", "search", 115),
    ("v2", "search", 125),
    ("v1", "answer", 250),
    ("v2", "answer", 920),
]
groups = defaultdict(list)
for version, step, tokens in rows:
    groups[version, step].append(tokens)
for step in sorted({row[1] for row in rows}):
    a, b = [median(groups[v, step]) for v in ("v1", "v2")]
    print(step, "median token change", b - a, "investigate" if b > 2 * a else "stable")
