"""Detect circular waits and report blockers."""

from graphlib import TopologicalSorter, CycleError

waits = {"shipping": {"refund"}, "refund": {"shipping"}, "notify": {"refund"}}
try:
    list(TopologicalSorter(waits).static_order())
except CycleError as err:
    print("Blocked chain", " -> ".join(err.args[1]))
    # A supervisor supplies the missing shipping decision.
    waits["shipping"].clear()
    print("After escalation", list(TopologicalSorter(waits).static_order()))
