"""Minimize data in an action audit trail."""

import json

events = [
    {
        "actor": "reviewer",
        "target": "draft",
        "decision": "review",
        "note": "internal text",
    },
    {
        "actor": "editor",
        "target": "draft",
        "decision": "allow",
        "content": "private draft",
    },
]
fields = ("actor", "target", "decision")
for i, event in enumerate(events, 1):
    safe = {key: event[key] for key in fields}
    print(json.dumps({"sequence": i, **safe}))
    assert "content" not in safe and "note" not in safe
