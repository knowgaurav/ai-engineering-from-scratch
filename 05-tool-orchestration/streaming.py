"""Reassemble interleaved JSON arguments by call ID."""

from collections import defaultdict
import json

chunks = [
    ("a", '{"city":"Pu', False),
    ("b", '{"city":"London"}', True),
    ("a", 'ne"}', True),
    ("c", '{"city":', False),
]
buffers = defaultdict(str)
for key, delta, done in chunks:
    buffers[key] += delta
    if done:
        payload = json.loads(buffers.pop(key))
        print("Complete", key, payload)
print("Unfinished calls held back", list(buffers))
