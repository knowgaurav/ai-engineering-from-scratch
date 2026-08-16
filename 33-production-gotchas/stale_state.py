"""Reject superseded memories before acting."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Snapshot:
    version: int
    remaining: int


def reserve(view, current, count):
    if view.version != current.version:
        return "refresh", current
    if not 0 < count <= current.remaining:
        return "decline", current
    return "accepted", Snapshot(current.version + 1, current.remaining - count)


view = Snapshot(1, 3)
live = view
for quantity in (2, 2):
    decision, live = reserve(view, live, quantity)
    print(decision, live)
print("After refresh", reserve(live, live, 2))
