"""Preserve original constraints after summarization."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Contract:
    scope: str
    limit: int
    approval_required: bool


original = Contract("draft", 15, True)
for summary in [original, Contract("send", 15, True), Contract("draft", 20, False)]:
    diff = {
        key: (value, getattr(summary, key))
        for key, value in vars(original).items()
        if value != getattr(summary, key)
    }
    print("Rebuild from original" if diff else "No drift", diff)
