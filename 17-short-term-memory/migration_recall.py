"""Compare short-term memory strategies on the 10-step database migration fixture.

Evaluates exact retention of critical fields ('restore_snapshot orders_07', '4 hours')
across: full history, message trimming (on a noisy message history), sliding window,
lossy rolling summary vs structured rolling summary, hierarchical summary,
semantic recall (local MiniLM), and a production hybrid view.
"""

from fastembed import TextEmbedding

STEPS = [
    "Rollback command: restore_snapshot orders_07. Rollback window: 4 hours. Snapshot validated.",
    "Inventory contains users, orders and order items.",
    "Slow queries on total require an index before the cutover.",
    "Orphaned order items need referential integrity repair.",
    "A stored procedure uses a retired status field.",
    "A trigger is disabled for the migration.",
    "Read replicas are synchronized with the primary.",
    "The rehearsal finished in 38 minutes.",
    "Row counts are consistent after copying.",
    "Checksums agree and the new schema is active.",
]
LOW_SIGNAL = {"ok", "got it", "thanks", "sounds good"}
NOISY_STEPS = [
    STEPS[0], "ok", STEPS[1], "got it", STEPS[2], STEPS[3], "thanks",
    STEPS[4], STEPS[5], STEPS[6], "sounds good", STEPS[7], STEPS[8], STEPS[9],
]

QUESTION = "Which rollback command restores the database and how long is the recovery window?"
REQUIRED = ("restore_snapshot orders_07", "4 hours")


def trim_noise(history):
    """Message trimming: drop low-signal acknowledgements with zero LLM calls."""
    return [step for step in history if step.strip().lower() not in LOW_SIGNAL]


def structured_summary(history):
    """Extractive rolling summary that preserves labelled operational fields."""
    return [
        sentence.strip()
        for step in history
        for sentence in step.split(".")
        if sentence.strip().startswith(("Rollback command:", "Rollback window:"))
    ]


def lossy_rolling_summary(history):
    """Illustrates summary drift: fluent prose drops exact command IDs over rewrites."""
    return [
        f"Summary of {len(history)} earlier migration steps: verified snapshot backup, "
        "checked indexes, cleaned orphaned rows, and prepared replicas before cutover."
    ]


def hierarchical_summary(history, chunk_size=3):
    """Two-level summarization: compress chunks (L1), then roll up into L2 summary."""
    l1_summaries = []
    for start in range(0, len(history), chunk_size):
        chunk = history[start : start + chunk_size]
        extracted = structured_summary(chunk)
        if extracted:
            l1_summaries.append(f"L1[{start+1}-{start+len(chunk)}]: " + "; ".join(extracted))
        else:
            l1_summaries.append(f"L1[{start+1}-{start+len(chunk)}]: {len(chunk)} schema/replica checks passed.")
    return ["L2 Rollup -> " + " | ".join(l1_summaries)]


def semantic_recall(history, top_k=2):
    """Local MiniLM semantic recall over older conversation turns."""
    model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", threads=2)
    query, *vectors = model.embed([QUESTION, *history])
    order = sorted(range(len(history)), key=lambda i: float(vectors[i] @ query), reverse=True)
    return [history[i] for i in order[:top_k]]


if __name__ == "__main__":
    recalled = semantic_recall(STEPS[:-2], top_k=1)
    views = {
        "full_noisy": NOISY_STEPS,
        "trimmed_only": trim_noise(NOISY_STEPS),
        "sliding_window_3": STEPS[-3:],
        "rolling_lossy": lossy_rolling_summary(STEPS[:-3]) + STEPS[-3:],
        "rolling_structured": structured_summary(STEPS[:-3]) + STEPS[-3:],
        "hierarchical_L2": hierarchical_summary(STEPS[:-2]) + STEPS[-2:],
        "semantic_recall": semantic_recall(STEPS, top_k=2),
        "production_hybrid": structured_summary(STEPS[:-2]) + recalled + STEPS[-2:],
    }

    for mode, view in views.items():
        context = "\n".join(view)
        retained = sum(field in context for field in REQUIRED)
        print(f"{mode:20s} | chars={len(context):4d} | exact fields={retained}/{len(REQUIRED)}")
        if mode == "semantic_recall":
            print("  Retrieved steps:", [STEPS.index(step) + 1 for step in view])
