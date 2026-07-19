"""Carry failed checks into a fresh iteration."""

from correct_quote import propose, check
from pathlib import Path
from tempfile import TemporaryDirectory
import json


def iteration(path):
    feedback = json.loads(path.read_text()) if path.exists() else {}
    candidate = propose(feedback)
    gaps = check(candidate)
    path.write_text(json.dumps(gaps))
    return candidate, gaps


with TemporaryDirectory() as folder:
    for attempt in range(3):
        draft, missing = iteration(Path(folder) / "feedback.json")
        print(attempt, draft, "next feedback", missing)
        if not missing:
            break
    else:
        print("Escalate unresolved quantities")
