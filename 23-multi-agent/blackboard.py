"""Resolve conflicting updates to shared findings."""


class Board:
    def __init__(self):
        self.version = 0
        self.evidence = {}

    def write(self, expected, source, detail):
        if self.version != expected:
            return False
        self.evidence[source] = detail
        self.version += 1
        return True


board = Board()
snapshot = board.version
print("Metrics accepted", board.write(snapshot, "metrics", "Latency rose"))
if not board.write(snapshot, "logs", "Timeouts"):
    print("Stale view, merge after reloading", board.evidence)
    board.write(board.version, "logs", "Timeouts")
print(board.version, board.evidence)
