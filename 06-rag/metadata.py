"""Scope evidence by year and quarter."""

from decimal import Decimal

rows = [(2025, 1, "10"), (2025, 4, "12"), (2026, 1, "15")]


def revenue(year, quarter):
    matches = [
        Decimal(amount)
        for y, q, amount in rows
        if y == year and (quarter is None or quarter == q)
    ]
    if not matches:
        return "No report for that period"
    if len(matches) > 1:
        return "Which quarter?"
    return f"USD {matches[0]}M"


for key in [(2025, None), (2026, 1), (2026, 3)]:
    print(key, revenue(*key))
