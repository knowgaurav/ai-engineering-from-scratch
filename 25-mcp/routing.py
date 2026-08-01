"""Keep same-named tools on separate sessions."""

from discovery import discover, route

sessions = {
    name: {"status": "connected", "tools": [{"name": "search"}]}
    for name in ["docs", "issues"]
}
for availability in ["connected", "offline"]:
    sessions["issues"]["status"] = availability
    routes, skipped = discover(sessions, {"docs.search", "issues.search"})
    print("Excluded", skipped)
    for i, name in enumerate(routes):
        print(route(routes, name, {"query": "refund"}, i + 1))
