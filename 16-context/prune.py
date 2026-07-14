"""Remove duplicates and stale context before packing."""

from pack_context import ContextItem, assemble_context

items = [
    ContextItem("ticket-v1", "evidence", 100, 0.98, stale=True),
    ContextItem("ticket-v2", "evidence", 100, 0.88),
    ContextItem("ticket-v2", "evidence", 100, 0.92),
    ContextItem(
        "logs",
        "tool_output",
        300,
        0.7,
        compressed_tokens=40,
        compressed_summary="Request timed out",
    ),
]
for total in (240, 550):
    decisions, order, remaining = assemble_context(
        items, total, {"system": 20, "memory": 20, "query": 20, "output": 40}
    )
    print(*decisions, order, remaining, sep="\n")
