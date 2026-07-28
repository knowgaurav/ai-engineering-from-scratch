"""Reassign a task when evidence is missing."""

from incident import investigate

queue = ["metrics", "deploys"]
reports = {}
for budget in range(3, 0, -1):
    if not queue:
        break
    worker = queue.pop(0)
    reports[worker] = investigate(worker)
    if worker == "metrics" and "logs" not in queue:
        queue.insert(0, "logs")
    print(worker, reports[worker].detail, "remaining", budget - 1)
print("Missing sources", {"logs", "metrics", "deploys"} - reports.keys())
