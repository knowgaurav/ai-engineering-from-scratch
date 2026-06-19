"""Compare cosine, dot product and Euclidean distance."""

from math import dist, hypot


def unit(v):
    return tuple(x / hypot(*v) for x in v)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


q = (1, 0)
for point in [(1, 0), (10, 4), (0, 1), (-1, 0)]:
    a, b = unit(q), unit(point)
    print(
        point,
        "dot",
        dot(q, point),
        "cosine",
        round(dot(a, b), 3),
        "distance",
        round(dist(q, point), 3),
    )
    assert abs(dist(a, b) ** 2 - (2 - 2 * dot(a, b))) < 1e-8
