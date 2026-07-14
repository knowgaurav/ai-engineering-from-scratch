"""Context budgeting, 5-stage pipeline (prune, compress, select, order) and Lost-in-the-Middle placement.

Token counts are deterministic estimates (~words/chars or supplied fixture sizes) for offline demonstration.
"""

from dataclasses import dataclass


@dataclass
class ContextItem:
    item_id: str
    zone: str  # "evidence" or "tool_output"
    tokens: int
    relevance: float
    stale: bool = False
    compressed_tokens: int | None = None
    compressed_summary: str | None = None


def assemble_context(
    items: list[ContextItem],
    window_tokens: int,
    fixed_zones: dict[str, int],
):
    """Run Prune -> Select/Compress -> Order under a hard token window."""
    budget = window_tokens - sum(fixed_zones.values())
    if budget < 0:
        raise ValueError("Fixed zones (output, system, memory, query) exceed the context window")

    decisions: list[tuple[str, str, int, str]] = []
    seen_ids: set[str] = set()
    kept_evidence: list[tuple[float, str, int]] = []
    kept_tools: list[tuple[float, str, int]] = []

    # Stage 1–2: Prune duplicates & stale items, then Select / Compress by relevance.
    for item in sorted(items, key=lambda x: -x.relevance):
        if item.stale:
            decisions.append((item.item_id, "PRUNED_STALE", 0, "Superseded by newer check"))
            continue
        if item.item_id in seen_ids:
            decisions.append((item.item_id, "PRUNED_DUPLICATE", 0, "Duplicate across retrievers"))
            continue
        seen_ids.add(item.item_id)

        if item.tokens <= budget:
            budget -= item.tokens
            decisions.append((item.item_id, "KEPT_FULL", item.tokens, f"Fits budget (rel={item.relevance:.2f})"))
            target = kept_evidence if item.zone == "evidence" else kept_tools
            target.append((item.relevance, item.item_id, item.tokens))
        elif item.compressed_tokens is not None and item.compressed_tokens <= budget:
            budget -= item.compressed_tokens
            decisions.append(
                (
                    item.item_id,
                    "COMPRESSED",
                    item.compressed_tokens,
                    f"Shrunk {item.tokens}->{item.compressed_tokens} tok; kept {item.compressed_summary}",
                )
            )
            target = kept_evidence if item.zone == "evidence" else kept_tools
            target.append((item.relevance, f"{item.item_id} [compressed]", item.compressed_tokens))
        else:
            decisions.append(
                (item.item_id, "DROPPED_BUDGET", 0, f"Needs {item.tokens} tok > {budget} left")
            )

    # Stage 3: Order to counter Lost-in-the-Middle (Primacy at start, Recency at end).
    prompt_order = [
        ("system_prompt [PRIMACY]", fixed_zones["system"]),
        ("user_memory", fixed_zones["memory"]),
        *((f"evidence:{name}", tok) for _, name, tok in kept_evidence),
        *((f"tool:{name}", tok) for _, name, tok in kept_tools),
        ("current_query [RECENCY]", fixed_zones["query"]),
    ]
    return decisions, prompt_order, budget


if __name__ == "__main__":
    fixed = {"output_reserve": 1000, "system": 400, "memory": 300, "query": 300}
    candidates = [
        ContextItem("tasks.py:TaskService.create_task", "evidence", 650, 0.96),
        ContextItem("tasks.py:TaskService.create_task", "evidence", 650, 0.91),  # hybrid dup
        ContextItem("billing.py:BillingService.charge_seat", "evidence", 420, 0.92),
        ContextItem(
            "pg_migration_raw_log",
            "tool_output",
            1200,
            0.88,
            compressed_tokens=140,
            compressed_summary="blocker=missing idx_orders_created_at, owner=db-team",
        ),
        ContextItem("old_schema_dump_v1", "tool_output", 500, 0.86, stale=True),
        ContextItem("audit.py:AuditLog.record", "evidence", 380, 0.78),
        ContextItem("auth.py:AuthService.login", "evidence", 450, 0.65),
    ]

    for label, window in [("Tight budget (3,300 tok -> 1,300 dynamic)", 3300), ("Roomier budget (5,000 tok -> 3,000 dynamic)", 5000)]:
        print(f"=== {label} ===")
        decisions, order, leftover = assemble_context(candidates, window, fixed)
        for item_id, status, tok, reason in decisions:
            print(f"  {status:<17} {tok:>4} tok | {item_id:<36} | {reason}")
        print(f"  Final prompt order (unused={leftover} tok, output_reserve={fixed['output_reserve']} tok):")
        for slot, tok in order:
            print(f"    -> {slot} ({tok} tok)")
        print()
