"""Store user rules across conversations."""

from langgraph.store.sqlite import SqliteStore
from tempfile import TemporaryDirectory
from pathlib import Path

with TemporaryDirectory() as folder:
    path = str(Path(folder) / "rules.db")
    with SqliteStore.from_conn_string(path) as memory:
        memory.setup()
        memory.put(("jaya", "rules"), "style", {"preference": "Use short lists"})
        memory.put(("jaya", "profile"), "language", {"preference": "Python"})
    with SqliteStore.from_conn_string(path) as memory:
        memory.setup()
        for owner, thread in [("jaya", "1"), ("jaya", "2"), ("lee", "1")]:
            rules = memory.search((owner, "rules"))
            print(owner, thread, [r.value["preference"] for r in rules])
