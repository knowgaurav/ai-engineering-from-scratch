"""Trace a changed function to affected endpoints."""

from schedule import affected_endpoints, minimal_doc_patch
from difflib import unified_diff
import json

existing = {"purpose": "Capture a customer payment", "errors": [400, 404]}
for symbol in ["internal_report", "format_currency"]:
    routes = affected_endpoints(symbol)
    print(symbol, routes)
    for route in routes:
        _, fields, after = minimal_doc_patch(existing, route, [400, 404, 409])
        assert fields == ["errors"]
        lines = lambda x: json.dumps(x, indent=2).splitlines()
        print(*unified_diff(lines(existing), lines(after), lineterm=""), sep="\n")
