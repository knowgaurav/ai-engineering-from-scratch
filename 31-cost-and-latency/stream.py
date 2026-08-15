"""Measure first-token latency and partial JSON."""

import json
from cost import timing

frames = [(140, '{"price":'), (260, " 19"), (300, "}")]
for stream in (frames[:2], frames):
    raw = "".join(text for _, text in stream)
    print(timing([0] + [t for t, _ in stream]))
    try:
        print("Validated payload", json.loads(raw))
    except json.JSONDecodeError:
        print("Incomplete response, hold downstream action")
