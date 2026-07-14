"""Move a critical fact without changing the budget."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "17-short-term-memory"))
from migration_recall import STEPS, REQUIRED

# Generate controlled prompts. Position alone cannot measure a model's accuracy.
for slot in (0, 5, 9):
    turns = STEPS[1:]
    turns.insert(slot, STEPS[0])
    text = "\n".join(turns)
    print(
        "slot", slot, "length", len(text), "character offset", text.index(REQUIRED[0])
    )
    print(
        "Retained by a last-350-character window:",
        all(x in text[-350:] for x in REQUIRED),
    )
