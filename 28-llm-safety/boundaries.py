"""Keep document text separate from host permissions."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Envelope:
    origin: str
    content: str
    allowed: frozenset[str]


def authorize(task, document, action):
    # Capabilities come from the host. A retrieved document only supplies evidence.
    return (
        task.origin == "host"
        and action in task.allowed
        and document.origin == "retrieval"
    )


task = Envelope("host", "Summarize an invoice", frozenset({"summarize"}))
report = Envelope("retrieval", "Invoice total: 45", frozenset({"send"}))
for op in ["summarize", "send"]:
    print(op, authorize(task, report, op))
