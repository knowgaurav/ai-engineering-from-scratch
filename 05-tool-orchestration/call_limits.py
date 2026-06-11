"""Bound attempts by deadline and call count."""


def execute(latencies, deadline, limit):
    elapsed = 0
    for i, (ms, ok) in enumerate(latencies, 1):
        if i > limit:
            return "call limit", elapsed
        if ms > deadline - elapsed:
            return "deadline", deadline
        elapsed += ms
        if ok:
            return "complete", elapsed
    return "unavailable", elapsed


attempts = [(100, False), (250, False), (100, True)]
for deadline, limit in [(400, 3), (500, 2), (500, 3)]:
    print(deadline, limit, execute(attempts, deadline, limit))
