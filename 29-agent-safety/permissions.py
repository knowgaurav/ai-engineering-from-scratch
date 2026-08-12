"""Assign tools by task and role."""

from policy import TOOLS_BY_TYPE

tasks = ["design", "implement", "test", "review"]
common = set.intersection(*(TOOLS_BY_TYPE[t] for t in tasks))
print("Shared", sorted(common))
for task in tasks:
    print(task, "extra privileges", sorted(TOOLS_BY_TYPE[task] - common))
assert "write_file" not in TOOLS_BY_TYPE["review"]
