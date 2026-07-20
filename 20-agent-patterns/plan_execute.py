"""Schedule independent work before verification."""

from graphlib import TopologicalSorter

tasks = {
    "quote": ["stock", "prices"],
    "verify": ["quote", "requirements"],
    "requirements": [],
    "stock": [],
    "prices": [],
}
plan = TopologicalSorter(tasks)
plan.prepare()
finished = set()
while plan.is_active():
    batch = plan.get_ready()
    print("Concurrent steps", batch)
    for step in batch:
        assert set(tasks[step]) <= finished
    finished.update(batch)
    plan.done(*batch)
