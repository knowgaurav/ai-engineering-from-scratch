"""Match responses by ID across concurrent requests."""

import json

pending = {3: "list files", 4: "find quota"}
replies = [
    {"jsonrpc": "2.0", "id": 4, "result": {"isError": True}},
    {"jsonrpc": "2.0", "id": 3, "result": {"isError": False}},
    {"jsonrpc": "2.0", "id": 3, "result": {}},
]
for line in map(json.dumps, replies):
    msg = json.loads(line)
    task = pending.pop(msg["id"], None)
    if task is None:
        print("Ignored duplicate", msg["id"])
    elif "error" in msg:
        print(task, "protocol error")
    else:
        print(task, "tool rejected" if msg["result"]["isError"] else "ok")
print("Outstanding", pending)
