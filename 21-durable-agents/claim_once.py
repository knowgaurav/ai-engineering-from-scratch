"""Compete for one task with two workers."""

from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from pathlib import Path
from task_plan import PlannedTask, SQLiteTaskStore

with TemporaryDirectory() as tmp:
    db = SQLiteTaskStore(Path(tmp) / "queue.db")
    project = db.create_project(
        "site",
        "write a page",
        [PlannedTask("brief", "Scope", "design", [], ["brief.md"])],
    )
    with ThreadPoolExecutor(2) as workers:
        claims = list(workers.map(db.claim_task, ["brief", "brief"]))
    print("Competing claims", claims)
    assert sum(claims) == 1
    db.complete_task("brief", "Scope approved")
    print(db.status_report(project))
