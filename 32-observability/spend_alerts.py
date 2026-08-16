"""Enforce user and feature budgets independently."""

from trace_cost import BudgetGuard

guard = BudgetGuard(500, 800, 1000)
for owner, feature, cost in [
    ("a", "chat", 450),
    ("a", "search", 100),
    ("b", "chat", 400),
    ("b", "search", 400),
]:
    decision, reason = guard.pre_call_check(owner, feature, "reply", cost)
    if decision == 200:
        guard.record(owner, feature, "reply", cost)
    print(owner, feature, reason)
print("Charged", guard.by_user)
