"""Bind approval to the reviewed change."""

from dataclasses import dataclass, replace
from difflib import unified_diff


@dataclass(frozen=True)
class Draft:
    text: str
    revision: int = 1


def edit(draft, text):
    print(
        *unified_diff(draft.text.splitlines(), text.splitlines(), lineterm=""), sep="\n"
    )
    return replace(draft, text=text, revision=draft.revision + 1)


proposal = edit(Draft("Refund 20 percent"), "Refund 10 percent")
for approved in (1, 2):
    print(
        approved, "current" if approved == proposal.revision else "request new approval"
    )
