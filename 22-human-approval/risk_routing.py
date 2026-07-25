"""Escalate high-impact actions by policy."""


def route(action, cost, external):
    if action not in {"read", "draft", "send", "purchase"} or cost < 0:
        return "deny"
    if action == "purchase" and cost > 500:
        return "finance review"
    if external or action in {"purchase", "send"}:
        return "owner review"
    return "allow"


for request in [
    ("read", 0, False),
    ("send", 0, True),
    ("purchase", 501, True),
    ("other", 10, False),
]:
    print(request, route(*request))
