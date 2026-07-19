"""Reject stale profile revisions."""

from profile import DualMemoryDB, MemoryRecord
from tempfile import TemporaryDirectory
from pathlib import Path

with TemporaryDirectory() as folder:
    db = DualMemoryDB(Path(folder) / "profile.db")
    owner = ("u1", "profile")
    for revision, value in [(1, "Go"), (3, "Python"), (2, "Java"), (3, "C++")]:
        accepted = db.upsert(
            owner, "language", MemoryRecord("semantic", value, revision, "preferences")
        )
        print(
            revision, value, "saved" if accepted else "stale", db.get(owner, "language")
        )
    db.close()
