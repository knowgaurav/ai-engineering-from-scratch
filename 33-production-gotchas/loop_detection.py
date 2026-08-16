"""Stop repeated actions without progress."""


def monitor(actions, max_turns):
    seen = set()
    for step, (action, revision) in enumerate(actions, 1):
        if step > max_turns:
            return "budget exhausted"
        key = (action, revision)
        if key in seen:
            return f"stalled on {key}"
        seen.add(key)
    return "finished"


for trail in [
    [("find", 1), ("read", 1), ("find", 1)],
    [("find", 1), ("find", 2)],
    [("find", v) for v in range(5)],
]:
    print(trail, monitor(trail, 3))
