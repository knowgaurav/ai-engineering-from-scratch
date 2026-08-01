"""DAG scheduling, PR revision deduplication, finding checks and minimal doc diffs."""

import ast
from collections import deque
from graphlib import CycleError, TopologicalSorter

REQUIRES = {
    "diff": set(),
    "billing": {"diff"},
    "notifications": {"diff"},
    "summary": {"billing", "notifications"},
}


def schedule(dependencies, failures):
    """Produce parallel batches and propagate failure as blocked downstream work."""
    graph = TopologicalSorter(dependencies)
    graph.prepare()
    status = {}
    while graph.is_active():
        batch = sorted(graph.get_ready())
        print("Ready:", batch)
        for task in batch:
            if any(status[parent] != "done" for parent in dependencies[task]):
                status[task] = "blocked"
            elif task in failures:
                status[task] = "failed"
            else:
                status[task] = "done"
        # The graph tracks processed nodes. The application tracks success.
        graph.done(*batch)
    return status


class PRCoordinator:
    """Deduplicate at-least-once webhooks and supersede stale PR revisions."""

    def __init__(self):
        self.seen_events = set()
        self.latest_commit = {}

    def ingest(self, repo, pr_id, commit_id):
        key = (repo, pr_id, commit_id)
        if key in self.seen_events:
            return "duplicate_ignored"
        self.seen_events.add(key)
        prior = self.latest_commit.get((repo, pr_id))
        self.latest_commit[(repo, pr_id)] = commit_id
        return f"queued (supersedes {prior})" if prior else "queued"

    def can_post(self, repo, pr_id, commit_id):
        return self.latest_commit.get((repo, pr_id)) == commit_id


def verify_finding(changed_lines, line, suggested_code):
    """Reject hallucinated line numbers and syntactically invalid patches."""
    if line not in changed_lines:
        return False, "line_not_in_diff"
    try:
        ast.parse(suggested_code)
    except SyntaxError:
        return False, "invalid_syntax"
    return True, "verified"


# Upstream call graph for API documentation drift: callee -> callers.
CALLERS = {
    "format_currency": ["create_payment", "internal_report"],
    "create_payment": ["POST /v1/payments"],
    "internal_report": [],
}


def affected_endpoints(symbol):
    """Walk upstream callers to find public API routes impacted by a code change."""
    endpoints, seen, queue = [], {symbol}, deque([symbol])
    while queue:
        node = queue.popleft()
        if node.startswith(("GET ", "POST ", "PUT ", "DELETE ")):
            endpoints.append(node)
        for parent in CALLERS.get(node, []):
            if parent not in seen:
                seen.add(parent)
                queue.append(parent)
    return endpoints


def minimal_doc_patch(doc_sections, endpoint, new_errors):
    """Update only the changed error-code block and preserve human-edited sections."""
    updated = dict(doc_sections)
    updated["errors"] = sorted(set(new_errors))
    changed_keys = [k for k in updated if updated[k] != doc_sections.get(k)]
    return endpoint, changed_keys, updated


if __name__ == "__main__":
    print("DAG schedule:", schedule(REQUIRES, {"billing"}))
    try:
        schedule({"a": {"b"}, "b": {"a"}}, set())
    except CycleError:
        print("Rejected circular dependencies")

    coord = PRCoordinator()
    print("\nPR webhook events:")
    for commit in ("c1", "c1", "c2"):
        print(" ", commit, "->", coord.ingest("payments", 42, commit))
    print("  Can post findings for c1?", coord.can_post("payments", 42, "c1"))
    print("  Can post findings for c2?", coord.can_post("payments", 42, "c2"))

    print("\nFinding verification:")
    print("  Valid line & code:", verify_finding({12, 13}, 12, "total = amount * 100"))
    print("  Hallucinated line:", verify_finding({12, 13}, 99, "total = amount * 100"))
    print("  Broken suggestion:", verify_finding({12, 13}, 13, "total = (amount *"))

    print("\nAPI documentation drift:")
    routes = affected_endpoints("format_currency")
    print("  Affected endpoints:", routes)
    existing = {"overview": "Human-written guide.", "errors": ["400", "401"]}
    endpoint, touched, patched = minimal_doc_patch(existing, routes[0], ["400", "401", "429"])
    print("  Patched endpoint:", endpoint, "touched sections:", touched)
    print("  Human overview preserved:", patched["overview"] == existing["overview"])
