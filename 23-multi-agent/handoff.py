"""Transfer evidence without sharing private context."""

from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class Handoff:
    ticket: str
    new_owner: str
    evidence: tuple[str, ...]
    open_question: str


def delegate(case):
    if not case["evidence"]:
        raise ValueError("Ask for an invoice number first")
    return Handoff(
        case["ticket"], "billing", tuple(case["evidence"]), "Was the charge duplicated?"
    )


case = {
    "ticket": "R42",
    "internal_notes": "do not forward",
    "evidence": ["Invoice 144", "Payment 205"],
}
packet = delegate(case)
case["evidence"].clear()
print(asdict(packet))
assert packet.evidence and "internal_notes" not in asdict(packet)
