"""Audit gold labels against current code spans."""

from ranking_metrics import GOLDEN_SET, load_ast_repo

ids = {row["id"] for row in load_ast_repo()}


def audit(index):
    missing = {key for c in GOLDEN_SET for key in c.truth if key not in index}
    return {
        "missing": sorted(missing),
        "unanswerable": sum(not c.truth for c in GOLDEN_SET),
    }


print("Current", audit(ids))
print(
    "After a file move",
    audit({key for key in ids if not key.startswith("billing.py:")}),
)
