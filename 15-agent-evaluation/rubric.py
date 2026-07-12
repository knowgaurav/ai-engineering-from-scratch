"""Compare rubric scores with human labels."""

from statistics import mean

# Score 0 = no next step, 1 = general advice, 2 = specific action.
reviews = [("A", 0, 0), ("B", 1, 2), ("C", 2, 0), ("D", 2, 2)]
print("Agreement", mean(int(h == j) for _, h, j in reviews))
print("Mean absolute error", mean(abs(h - j) for _, h, j in reviews))
for case, h, j in sorted(reviews, key=lambda r: abs(r[1] - r[2]), reverse=True):
    if h != j:
        print("Review disagreement", case, h, j)
