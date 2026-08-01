"""Deduplicate events and supersede old revisions."""

from schedule import PRCoordinator

queue = PRCoordinator()
for event in ["v1", "v1", "v2", "v1"]:
    print(event, queue.ingest("billing", 17, event))
for finished in ["v2", "v1"]:
    print(finished, "publish" if queue.can_post("billing", 17, finished) else "discard")
