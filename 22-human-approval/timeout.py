"""Escalate expired requests without executing."""

from datetime import datetime, timedelta, timezone


def result(created, now, decision):
    if now < created:
        raise ValueError("Invalid review time")
    if now - created >= timedelta(minutes=15):
        return "expired, notify supervisor"
    return {"approve": "accepted", "reject": "declined"}.get(decision, "pending")


start = datetime(2025, 1, 1, tzinfo=timezone.utc)
for minutes, answer in [(3, None), (12, "reject"), (14, "approve"), (15, "approve")]:
    print(minutes, answer, result(start, start + timedelta(minutes=minutes), answer))
