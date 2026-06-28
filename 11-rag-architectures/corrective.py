"""Correct stale retrieval with a bounded fallback."""

from graph_lookup import build_code_graph

_, snippets = build_code_graph()


def retrieve(symbol, scope, retries):
    for attempt in range(retries + 1):
        candidates = scope if attempt == 0 else snippets
        matches = [key for key in candidates if key.split(".")[-1] == symbol]
        if len(matches) == 1:
            key = matches[0]
            return key, snippets[key].splitlines()[0]
        print("Insufficient evidence", symbol, "attempt", attempt + 1)
    return "abstain", None


for symbol in ["refund_window_days", "export_invoice"]:
    print(retrieve(symbol, ["AuthService.login"], 1))
