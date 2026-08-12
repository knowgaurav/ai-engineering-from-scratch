"""Limit writes to an approved draft."""

from pathlib import Path
from tempfile import TemporaryDirectory
from policy import Request, decide

with TemporaryDirectory() as folder:
    root = Path(folder).resolve()
    for i, (action, target) in enumerate(
        [
            ("read", "draft.md"),
            ("replace", "draft.md"),
            ("replace", "final.md"),
            ("remove", "draft.md"),
        ]
    ):
        print(action, target, decide(root, Request(str(i), action, target)))
